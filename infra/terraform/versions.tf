terraform {
  required_version = ">= 1.17, < 2.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
  }

  # Configuración parcial: bucket y prefix se cargan desde envs/<env>.gcs.tfbackend
  backend "gcs" {}
}
