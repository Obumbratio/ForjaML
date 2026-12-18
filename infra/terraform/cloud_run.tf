# Servicio Cloud Run v2 que expone la API de inferencia de ForjaML.
resource "google_cloud_run_v2_service" "api" {
  name                 = local.service_name
  location             = var.region
  ingress              = "INGRESS_TRAFFIC_ALL"
  invoker_iam_disabled = true # API pública sin asignar roles/run.invoker a allUsers
  deletion_protection  = local.is_prod

  template {
    service_account                  = google_service_account.runtime.email
    max_instance_request_concurrency = 40
    timeout                          = "60s"

    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8000
      }

      resources {
        limits = {
          cpu    = var.cpu
          memory = var.memory
        }
        cpu_idle          = true # CPU asignada solo durante requests (requisito del free tier)
        startup_cpu_boost = true # Acelera el arranque en frío (descarga e import del modelo)
      }

      env {
        name  = "FORJAML_MODEL_URI"
        value = "gs://${google_storage_bucket.models.name}/${var.model_prefix}"
      }

      env {
        name  = "FORJAML_THRESHOLD"
        value = tostring(var.prediction_threshold)
      }

      env {
        name  = "FORJAML_LOG_LEVEL"
        value = var.log_level
      }
    }
  }

  # Terraform gestiona la infraestructura (CPU, memoria, IAM, env vars), mientras que
  # el pipeline de CI/CD despliega nuevas versiones de la imagen en cada push a main.
  # Ignorar la imagen y los metadatos que escribe gcloud/deploy-cloudrun evita que un
  # terraform apply posterior revierta el servicio a la imagen inicial placeholder.
  lifecycle {
    ignore_changes = [
      template[0].containers[0].image,
      client,
      client_version,
      template[0].labels,
      template[0].annotations,
      template[0].revision,
    ]
  }

  depends_on = [
    google_project_service.required,
    google_storage_bucket_iam_member.runtime_reads_models,
  ]
}

# Permiso mínimo para que la SA de deploy (GitHub Actions) actualice únicamente este servicio.
resource "google_cloud_run_v2_service_iam_member" "deployer_manages_service" {
  project  = var.project_id
  location = google_cloud_run_v2_service.api.location
  name     = google_cloud_run_v2_service.api.name
  role     = "roles/run.developer"
  member   = "serviceAccount:${google_service_account.deployer.email}"
}
