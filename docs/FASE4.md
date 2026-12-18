# Fase 4 — Despliegue en Cloud Run con Terraform y CI/CD

## 1. Resumen

En la Fase 4 se llevó **ForjaML** a producción en Google Cloud Platform (`forjaml-uriel-01`, región `us-central1`). Toda la infraestructura de ambos entornos (`dev` y `prod`) está declarada en Terraform con estado remoto separado en GCS, y cada merge a `main` construye una única imagen Docker, la publica en GHCR, la promueve por digest exacto a Artifact Registry, la despliega automáticamente en **Cloud Run `dev`** con smoke test y, tras aprobación manual, la promueve a **Cloud Run `prod`**.

---

## 2. Diagramas de flujo

### Flujo de código y CI/CD

```text
Pull Request -> main
  └─ ci.yml:
       ├─ lint (ruff check + format) -> test (pytest) -> docker (build + /health == 503 sin modelo)
       └─ terraform (fmt -check + init -backend=false + validate)   [en paralelo]

Merge / push -> main (omitiendo **.md y docs/**)
  └─ deploy.yml:
       build-and-push (Docker -> GHCR: :sha y :latest, exporta image + digest)
            │
            ▼
       deploy-dev (WIF -> copia por digest GHCR -> GAR dev -> Cloud Run dev -> smoke test)
            │
            ▼  [aprobación manual en GitHub Environment "prod"]
       deploy-prod (WIF -> copia por digest GHCR -> GAR prod -> Cloud Run prod -> smoke test)
```

### Flujo de publicación y carga del modelo

```text
MLflow Model Registry local/Compose (models:/forjaml-churn@staging)
  │
  ▼  uv run python -m scripts.publish_model --bucket forjaml-uriel-01-forjaml-<env>
Bucket GCS: gs://forjaml-uriel-01-forjaml-<env>/models/forjaml-churn/current/
  ├─ model/            (MLmodel, model.pkl, conda.yaml, ...)
  └─ model_meta.json   (model_name, model_alias, model_version, run_id, published_at, source_tracking_uri)
  │
  ▼  Cloud Run arranca con FORJAML_MODEL_URI=gs://.../models/forjaml-churn/current
src/serving/model_loader.py -> load_model() -> load_model_from_uri()
  └─ descarga el prefijo a un TemporaryDirectory, lee model_meta.json, carga model/ y valida predict_proba
```

---

## 3. Recursos de Terraform (`infra/terraform/`)

Cada entorno (`dev` y `prod`) administra **19 recursos** en GCP (estado remoto en `gs://forjaml-uriel-01-tfstate` bajo los prefijos `forjaml/dev` y `forjaml/prod`):

| Archivo | Recursos / bloque | Para qué |
|---|---|---|
| `versions.tf` | `terraform` (`>= 1.17, < 2.0`), `hashicorp/google ~> 8.12`, `backend "gcs" {}` | Fija versiones y declara backend GCS parcial completado por `envs/<env>.gcs.tfbackend`. |
| `providers.tf` | `provider "google"` con `default_labels` | Configura proyecto, región y etiquetas comunes (`app=forjaml`, `env`, `managed_by=terraform`). |
| `variables.tf` / `main.tf` / `envs/*` | 13 variables (`env` validado a `dev`/`prod`), `locals`, `.tfvars` y `.gcs.tfbackend` | Parametriza los dos entornos (`max_instances = 1` en `dev`, `2` en `prod`) y sus backends. |
| `apis.tf` | `7 × google_project_service.required` (`run`, `artifactregistry`, `iam`, `iamcredentials`, `sts`, `storage`, `cloudresourcemanager`) | Habilita las APIs necesarias con `disable_on_destroy = false` para que destruir `dev` no apague APIs usadas por `prod`. |
| `registry.tf` | `1 × google_artifact_registry_repository.api` (`forjaml-<env>`, `DOCKER`) | Almacena imágenes para Cloud Run con limpieza automática (`borrar-sin-tag`, `borrar-antiguas` 30d y `conservar-3-recientes` `KEEP` 3). |
| `storage.tf` | `1 × google_storage_bucket.models` (`forjaml-uriel-01-forjaml-<env>`) | Guarda los artefactos del modelo (`US-CENTRAL1`, `STANDARD`, UBLA, acceso público bloqueado, versionado y borrado de `ARCHIVED` con > 3 versiones más nuevas). |
| `iam.tf` | `8` recursos: SAs `runtime` y `deployer`, permisos de bucket/AR/impersonación y Workload Identity Federation (`pool` + `provider` OIDC + binding) | Aplica mínimo privilegio por recurso (sin `google_project_iam_*`) y permite autenticación sin llaves JSON desde GitHub Actions (`refs/heads/main`). |
| `cloud_run.tf` | `2` recursos: `google_cloud_run_v2_service.api` (`forjaml-api-<env>`) y `google_cloud_run_v2_service_iam_member.deployer_manages_service` | Expone la API pública (`invoker_iam_disabled = true`, `cpu_idle = true`, `startup_cpu_boost = true`, `FORJAML_MODEL_URI`) y otorga `roles/run.developer` a la SA de deploy solo sobre ese servicio. |
| `outputs.tf` | `10` outputs (incluyendo `service_url`, `model_uri`, `workload_identity_provider` y `github_environment_variables`) | Entrega URLs, buckets y el mapa exacto de variables para configurar los GitHub Environments `dev` y `prod`. |

---

## 4. Identidades y permisos

No se asigna ningún rol a nivel de proyecto (`google_project_iam_*`) a las cuentas de servicio: todos los permisos están acotados al recurso mínimo necesario de su entorno.

| Identidad | Puede | No puede |
|---|---|---|
| **SA runtime** (`forjaml-run-<env>`) | Leer objetos del bucket de modelos de su entorno (`roles/storage.objectViewer` en `google_storage_bucket.models`). | Escribir o borrar en GCS, subir/leer imágenes en Artifact Registry, desplegar en Cloud Run ni acceder a recursos del otro entorno o del proyecto. |
| **SA deploy** (`forjaml-deploy-<env>`) | Subir imágenes a su repositorio de Artifact Registry (`roles/artifactregistry.writer`), actuar como la SA de runtime (`roles/iam.serviceAccountUser`) y actualizar únicamente su servicio Cloud Run (`roles/run.developer`). | Leer/escribir buckets de modelos, modificar IAM/WIF, crear/borrar otros servicios o tocar recursos del otro entorno. |
| **GitHub Actions vía WIF** (`github-<env>/github-actions`) | Intercambiar el token OIDC por credenciales temporales de `forjaml-deploy-<env>` **solo** si `repository_owner_id == '193641733'`, `repository == 'Obumbratio/ForjaML'` y `ref == 'refs/heads/main'`. | Autenticarse desde forks, Pull Requests, otras ramas u otros repositorios, ni obtener permisos superiores a los de la SA de deploy. |
| **Tu usuario (`gcloud` / ADC)** | Ejecutar Terraform (`tf`) para crear/actualizar infraestructura, gestionar el bucket de `tfstate` y publicar modelos en los buckets de `dev`/`prod` con `scripts.publish_model`. | *(Cuenta administrativa humana; no se usa desde CI/CD ni dentro de los contenedores.)* |

---

## 5. Cómo operar

### Función `tf` en PowerShell (Terraform en Docker)

En este PC Windows, **Smart App Control** bloquea el binario nativo del provider descargado por Terraform. Para ejecutarlo sin modificar políticas del sistema, se definió la función `tf` en `$HOME\Documents\WindowsPowerShell\Microsoft.PowerShell_profile.ps1`:

```powershell
function tf {
    docker run --rm -i `
        -v "${PWD}:/work" -w /work `
        -v "$env:APPDATA\gcloud:/gcloud:ro" `
        -e GOOGLE_APPLICATION_CREDENTIALS=/gcloud/application_default_credentials.json `
        hashicorp/terraform:1.17.3 @args
}
```

Ejecútala siempre desde `infra/terraform/` y **entre comillas** los argumentos que lleven `=`.

### Crear o actualizar un entorno (`dev` o `prod`)

Al cambiar de entorno, corre **siempre** `tf init -reconfigure` con el backend correspondiente antes de `plan` o `apply`:

```powershell
cd infra/terraform
tf init -reconfigure "-backend-config=envs/<env>.gcs.tfbackend"
tf plan "-var-file=envs/<env>.tfvars" "-out=<env>.tfplan"
tf apply <env>.tfplan
```

### Publicar o promover un modelo a GCS

Desde la raíz del repositorio (como módulo Python para que resuelva `src`):

```powershell
# Simulación sin subir nada a GCS
uv run python -m scripts.publish_model --bucket forjaml-uriel-01-forjaml-dev --dry-run

# Publicar el alias @staging en dev (o en forjaml-uriel-01-forjaml-prod para prod)
uv run python -m scripts.publish_model --bucket forjaml-uriel-01-forjaml-dev
```

*(Si el modelo vive en el MLflow de Docker Compose, añade `--tracking-uri http://localhost:5000`. Cloud Run descargará la nueva versión en el siguiente arranque en frío o al forzar una nueva revisión.)*

### Volver a un modelo anterior (rollback de modelo)

1. **Desde las versiones del bucket GCS** (`versioning` conserva hasta 3 versiones archivadas):

```powershell
# Listar generaciones disponibles (incluye versiones archivadas)
gcloud storage ls -a gs://forjaml-uriel-01-forjaml-prod/models/forjaml-churn/current/

# Restaurar los archivos deseados copiando desde su #<generation> sobre la ruta actual
gcloud storage cp "gs://forjaml-uriel-01-forjaml-prod/models/forjaml-churn/current/model_meta.json#<GENERATION>" `
  gs://forjaml-uriel-01-forjaml-prod/models/forjaml-churn/current/model_meta.json
```

2. **O desde MLflow Model Registry:** asigna un alias a la versión anterior y vuelve a publicar con `uv run python -m scripts.publish_model --bucket forjaml-uriel-01-forjaml-<env> --alias <alias>`.

### Volver a una imagen anterior (rollback de código)

1. **Redirigiendo tráfico a una revisión previa de Cloud Run (instantáneo):**

```powershell
gcloud run revisions list --service forjaml-api-prod --region us-central1
gcloud run services update-traffic forjaml-api-prod --region us-central1 --to-revisions=<NOMBRE_REVISION>=100
```

2. **O redesplegando un SHA anterior desde Artifact Registry** (las 3 imágenes más recientes siempre se conservan por la política `KEEP`):

```powershell
gcloud run deploy forjaml-api-prod `
  --region us-central1 `
  --image us-central1-docker.pkg.dev/forjaml-uriel-01/forjaml-prod/forjaml-api:<SHA_ANTERIOR>
```

### Destruir `dev` y protección de `prod`

```powershell
cd infra/terraform
tf init -reconfigure "-backend-config=envs/dev.gcs.tfbackend"
tf destroy "-var-file=envs/dev.tfvars"
```

- En `dev`, `deletion_protection = false` en Cloud Run y `force_destroy = true` en GCS permiten destruir y recrear el entorno limpiamente.
- En `prod`, `local.is_prod` activa **`deletion_protection = true`** en `google_cloud_run_v2_service.api` y **`force_destroy = false`** en `google_storage_bucket.models`, impidiendo borrar el servicio o el bucket con artefactos por error. Además, `disable_on_destroy = false` en `apis.tf` garantiza que destruir `dev` no deshabilita las APIs que comparte `prod`.

---

## 6. Costos y control de presupuesto

- **Cloud Run (free tier):** `min_instances = 0` (escala a cero sin tráfico), `cpu_idle = true` (facturación solo durante requests), `1` vCPU y `1Gi` de memoria, dentro de la cuota mensual gratuita de solicitudes, vCPU-segundos y GiB-segundos.
- **Google Cloud Storage (free tier):** buckets en `US-CENTRAL1` con clase `STANDARD` (elegible para los 5 GB mensuales gratuitos) y regla de ciclo de vida que limita el historial archivado a 3 versiones.
- **Artifact Registry (free tier):** cuota gratuita de `0.5 GB` al mes; las políticas `borrar-sin-tag`, `borrar-antiguas` (`30d`) y `conservar-3-recientes` (`KEEP` 3) mantienen el uso controlado.
- **Alerta de presupuesto:** configurada en Cloud Billing con un umbral de **5 USD** mensuales para recibir aviso temprano ante cualquier desvío.

---

## 7. Decisiones de diseño

| Decisión | Por qué |
|---|---|
| Modelo en GCS en vez de MLflow en la nube | Mantener un servidor MLflow gestionado en GCP requiere Cloud SQL (no es gratuito). Guardar `model/` + `model_meta.json` en un bucket GCS entra en el free tier y evita dependencias de red en tiempo de inferencia. |
| Copia de imagen GHCR → Artifact Registry por digest | Cloud Run solo despliega imágenes alojadas en Artifact Registry / GCR (no lee directamente desde GHCR). Usar `docker buildx imagetools create` copia exactamente el mismo digest sin reconstruir ni cambiar bytes entre `dev` y `prod`. |
| Workload Identity Federation (WIF) sin llaves JSON | Elimina secretos estáticos de larga duración en GitHub; cada workflow obtiene tokens OIDC efímeros válidos únicamente para `Obumbratio/ForjaML` en `refs/heads/main`. |
| Terraform ignora la imagen (`lifecycle.ignore_changes`) | Separa responsabilidades: Terraform gestiona infraestructura, IAM y variables de entorno, mientras `deploy.yml` despliega nuevas imágenes sin generar drift ni revertir a la imagen placeholder `hello`. |
| Un solo proyecto GCP con dos entornos (`dev` y `prod`) | Simplifica facturación y cuotas del free tier manteniendo aislamiento mediante sufijos (`-dev`/`-prod`), prefijos de `tfstate` separados (`forjaml/dev`, `forjaml/prod`), SAs y WIF pools propios por entorno. |
| `invoker_iam_disabled = true` en Cloud Run | Expone la API pública de demostración sin necesitar bindings explícitos de `roles/run.invoker` para `allUsers`. |
| Sin roles a nivel de proyecto (`google_project_iam_*`) | Minimiza el radio de impacto ante un compromiso: cada SA solo accede al bucket, repositorio o servicio exacto de su entorno. |

---

## 8. Resultados verificados

- **Proyecto y región:** `forjaml-uriel-01` en `us-central1`, con **19 recursos** administrados por Terraform en cada entorno (`dev` y `prod`).
- **URLs públicas activas:**
  - **Dev:** `https://forjaml-api-dev-yryjus3orq-uc.a.run.app`
  - **Prod:** `https://forjaml-api-prod-yryjus3orq-uc.a.run.app`
- **Smoke test (`scripts/smoke_test.py`):** **3/3 OK** (`/health`, `/model-info`, `/predict`) en `dev` y en `prod`.
- **Paridad de inferencia (`/predict` con `examples/sample_request.json`):** `label = "churn"`, `churn_probability = 0.8174`, modelo `forjaml-churn` **`v2`** — exactamente igual que en local y en Docker durante la Fase 3.
- **Pipeline de despliegue (Workflow Deploy #2):**
  - `build-and-push`: **3m 6s**
  - `deploy-dev`: **1m 44s**
  - `deploy-prod`: ejecutado y verificado tras aprobación manual en el environment `prod`.
- **Cero drift en Terraform:** `tf plan` sobre `dev` y `prod` reportó **sin cambios** después de los despliegues de CI (validando `lifecycle.ignore_changes` y `skip_default_labels: true`).
- **Tamaño de imagen:** **344 MB** comprimida en registry (incluyendo `google-cloud-storage`).

---

## 9. Problemas encontrados y solución

1. **Smart App Control de Windows bloqueaba `terraform-provider-google`:** al ejecutar `terraform validate` nativo en Windows, Application Control bloqueaba el ejecutable del provider recién descargado. **Solución:** encapsular Terraform en Docker mediante la función `tf` de PowerShell (`hashicorp/terraform:1.17.3`).
2. **PowerShell dividía `-var-file=envs/dev.tfvars` en el signo `=` / punto:** argumentos sin comillas fallaban al pasarlos a Terraform. **Solución:** encerrar siempre entre comillas dobles los argumentos con `=` (p. ej. `"-var-file=envs/dev.tfvars"`, `"-backend-config=envs/dev.gcs.tfbackend"`).
3. **`gcloud` fuera del `PATH` y bloqueado por `ExecutionPolicy`:** el SDK no era reconocido en nuevas sesiones de PowerShell y el perfil/scripts estaban restringidos. **Solución:** agregar la carpeta `bin` de Google Cloud SDK al `PATH` del usuario y ejecutar `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser`.
4. **Cuenta de facturación cerrada (`OPEN: False`):** no permitía vincular el proyecto `forjaml-uriel-01` ni habilitar APIs de Cloud Run. **Solución:** reactivar/actualizar (upgrade) la cuenta de facturación en Cloud Billing antes de vincular el proyecto.
5. **`scripts/publish_model.py` no encontraba el paquete `src` al invocarlo por ruta:** ejecutar `uv run python scripts/publish_model.py` dejaba `scripts/` como raíz en `sys.path`. **Solución:** ejecutarlo como módulo desde la raíz del repositorio: `uv run python -m scripts.publish_model --bucket <bucket>`.
