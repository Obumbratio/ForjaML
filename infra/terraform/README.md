# Infraestructura de ForjaML (Terraform + GCP)

Configuración modular de infraestructura en Google Cloud con estado remoto en GCS separado por entorno (`dev` y `prod`).

## Comandos por entorno

Ejecuta los comandos desde `infra/terraform/`:

### Entorno `dev`

```powershell
terraform init -reconfigure -backend-config=envs/dev.gcs.tfbackend
terraform plan -var-file=envs/dev.tfvars -out=dev.tfplan
terraform apply dev.tfplan
```

### Entorno `prod`

```powershell
terraform init -reconfigure -backend-config=envs/prod.gcs.tfbackend
terraform plan -var-file=envs/prod.tfvars -out=prod.tfplan
terraform apply prod.tfplan
```

## Advertencia al cambiar de entorno

Ambos entornos comparten esta carpeta y el mismo proyecto de GCP, pero usan prefijos de estado distintos en GCS (`forjaml/dev` y `forjaml/prod`).

**Al cambiar de entorno, ejecuta SIEMPRE `terraform init -reconfigure` con el archivo `-backend-config` del entorno destino** antes de correr `plan` o `apply`, para evitar mezclar o sobrescribir el estado del otro entorno.
