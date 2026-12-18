output "service_url" {
  description = "URL pública HTTPS del servicio Cloud Run."
  value       = google_cloud_run_v2_service.api.uri
}

output "service_name" {
  description = "Nombre del servicio Cloud Run."
  value       = google_cloud_run_v2_service.api.name
}

output "region" {
  description = "Región de Google Cloud donde corre el entorno."
  value       = var.region
}

output "artifact_registry_repo" {
  description = "Ruta Docker completa del repositorio en Artifact Registry."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.api.repository_id}"
}

output "model_bucket" {
  description = "Nombre del bucket GCS que almacena los artefactos del modelo."
  value       = google_storage_bucket.models.name
}

output "model_uri" {
  description = "URI GCS consumida por la API en FORJAML_MODEL_URI."
  value       = "gs://${google_storage_bucket.models.name}/${var.model_prefix}"
}

output "runtime_service_account" {
  description = "Email de la cuenta de servicio usada por Cloud Run en runtime."
  value       = google_service_account.runtime.email
}

output "deployer_service_account" {
  description = "Email de la cuenta de servicio usada por GitHub Actions para desplegar."
  value       = google_service_account.deployer.email
}

output "workload_identity_provider" {
  description = "Nombre completo del proveedor de Workload Identity Federation para GitHub Actions."
  value       = google_iam_workload_identity_pool_provider.github.name
}

output "github_environment_variables" {
  description = "Variables listas para configurar el GitHub Actions Environment de este entorno."
  value = {
    GCP_PROJECT_ID    = var.project_id
    GCP_REGION        = var.region
    GAR_REPOSITORY    = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.api.repository_id}"
    CLOUD_RUN_SERVICE = google_cloud_run_v2_service.api.name
    WIF_PROVIDER      = google_iam_workload_identity_pool_provider.github.name
    DEPLOYER_SA       = google_service_account.deployer.email
  }
}
