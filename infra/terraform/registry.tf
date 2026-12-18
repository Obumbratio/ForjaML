# Repositorio Docker en Artifact Registry para las imágenes de la API de ForjaML.
# El free tier de Artifact Registry incluye 0.5 GB de almacenamiento al mes;
# las políticas de limpieza evitan acumular imágenes viejas y salirse del límite gratuito.
resource "google_artifact_registry_repository" "api" {
  location      = var.region
  repository_id = "forjaml-${var.env}"
  format        = "DOCKER"
  description   = "Imágenes Docker de la API de ForjaML para el entorno ${var.env}."

  # Aplica las políticas de borrado realmente (no solo en modo simulación).
  cleanup_policy_dry_run = false

  # Elimina manifiestos/imágenes huérfanas sin tag que quedan tras sobrescribir tags.
  cleanup_policies {
    id     = "borrar-sin-tag"
    action = "DELETE"

    condition {
      tag_state = "UNTAGGED"
    }
  }

  # Elimina imágenes con más de 30 días para mantener el uso dentro del free tier de 0.5 GB.
  cleanup_policies {
    id     = "borrar-antiguas"
    action = "DELETE"

    condition {
      tag_state  = "ANY"
      older_than = "30d"
    }
  }

  # KEEP tiene prioridad sobre DELETE en Artifact Registry: siempre conserva las 3 versiones
  # más recientes incluso si superan los 30 días de antigüedad.
  cleanup_policies {
    id     = "conservar-3-recientes"
    action = "KEEP"

    most_recent_versions {
      keep_count = 3
    }
  }

  depends_on = [google_project_service.required]
}
