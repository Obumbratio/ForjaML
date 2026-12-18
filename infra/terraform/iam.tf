# =============================================================================
# 1. Cuenta de servicio de RUNTIME (identidad con la que ejecuta Cloud Run)
# =============================================================================
# Qué PUEDE hacer: leer objetos dentro del bucket de modelos de su entorno.
# Qué NO puede hacer: escribir ni borrar en GCS, subir imágenes a Artifact
# Registry, desplegar revisiones en Cloud Run ni acceder a otros recursos del proyecto.
resource "google_service_account" "runtime" {
  account_id   = "forjaml-run-${var.env}"
  display_name = "ForjaML API Runtime (${var.env})"
  description  = "Identidad de ejecución de la API de ForjaML en Cloud Run (${var.env})."

  depends_on = [google_project_service.required]
}

resource "google_storage_bucket_iam_member" "runtime_reads_models" {
  bucket = google_storage_bucket.models.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.runtime.email}"
}


# =============================================================================
# 2. Cuenta de servicio de DEPLOY (identidad usada por GitHub Actions)
# =============================================================================
# Qué PUEDE hacer: subir imágenes Docker a su repositorio en Artifact Registry,
# actuar como la SA de runtime al desplegar revisiones y (cuando exista cloud_run.tf)
# actualizar únicamente el servicio Cloud Run de su entorno.
# Qué NO puede hacer: no tiene roles a nivel de proyecto, no puede leer ni escribir
# el bucket de modelos, ni modificar IAM, redes u otros entornos.
resource "google_service_account" "deployer" {
  account_id   = "forjaml-deploy-${var.env}"
  display_name = "ForjaML GitHub Actions Deployer (${var.env})"
  description  = "Identidad usada por GitHub Actions para publicar y desplegar en ${var.env}."

  depends_on = [google_project_service.required]
}

resource "google_artifact_registry_repository_iam_member" "deployer_writes_registry" {
  project    = var.project_id
  location   = google_artifact_registry_repository.api.location
  repository = google_artifact_registry_repository.api.name
  role       = "roles/artifactregistry.writer"
  member     = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_service_account_iam_member" "deployer_acts_as_runtime" {
  service_account_id = google_service_account.runtime.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.deployer.email}"
}

# TODO(cloud_run.tf): agregar google_cloud_run_v2_service_iam_member con
# roles/run.developer sobre el servicio Cloud Run para google_service_account.deployer
# una vez que el servicio exista en cloud_run.tf.


# =============================================================================
# 3. Workload Identity Federation para GitHub Actions (autenticación sin llaves JSON)
# =============================================================================
# Qué PUEDE hacer: permitir que workflows de GitHub Actions emitidos únicamente
# desde el repositorio autorizado y la rama refs/heads/main intercambien su token
# OIDC por credenciales temporales de la SA de deploy.
# Qué NO puede hacer: ningún fork, PR externo, otra rama ni otro repositorio puede
# suplantar esta SA, y las credenciales obtenidas nunca exceden los permisos mínimos
# de google_service_account.deployer.
resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "github-${var.env}"
  display_name              = "GitHub Actions (${var.env})"
  description               = "Pool OIDC de Workload Identity Federation para GitHub Actions (${var.env})."

  depends_on = [google_project_service.required]
}

resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "github-actions"
  display_name                       = "GitHub Actions OIDC (${var.env})"
  description                        = "Proveedor OIDC restringido al propietario, repositorio y rama main."

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }

  attribute_mapping = {
    "google.subject"                = "assertion.sub"
    "attribute.repository"          = "assertion.repository"
    "attribute.repository_owner_id" = "assertion.repository_owner_id"
    "attribute.ref"                 = "assertion.ref"
  }

  attribute_condition = format(
    "assertion.repository_owner_id == '%s' && assertion.repository == '%s' && assertion.ref == 'refs/heads/main'",
    var.github_repository_owner_id,
    var.github_repository,
  )
}

resource "google_service_account_iam_member" "github_impersonates_deployer" {
  service_account_id = google_service_account.deployer.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.repository/${var.github_repository}"
}
