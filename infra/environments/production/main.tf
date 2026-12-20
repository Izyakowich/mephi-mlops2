terraform {
  required_version = ">= 1.10.0"
  required_providers {
    yandex = { source = "yandex-cloud/yandex", version = ">= 0.130, < 1.0" }
  }
  backend "s3" {
    endpoints = { s3 = "https://storage.yandexcloud.net" }
    region = "ru-central1"
    key = "production/terraform.tfstate"
    skip_region_validation = true
    skip_credentials_validation = true
    skip_requesting_account_id = true
    skip_s3_checksum = true
    skip_metadata_api_check = true
    use_path_style = true
    use_lockfile = true
  }
}
variable "folder_id" { type = string }
variable "zone" { type = string }
variable "admin_cidr" { type = string }
variable "artifact_bucket" { type = string }
variable "k8s_version" { type = string }
variable "enable_gpu" {
  type = bool
  default = false
}
provider "yandex" {
  folder_id = var.folder_id
  zone = var.zone
}
module "network" {
  source = "../../modules/network"
  name = "scoring-production"
  zones = ["ru-central1-a", "ru-central1-b", "ru-central1-d"]
  admin_cidr = var.admin_cidr
}
module "kubernetes" {
  source = "../../modules/kubernetes"
  name = "scoring-production"
  folder_id = var.folder_id
  zone = var.zone
  network_id = module.network.network_id
  subnet_ids = module.network.subnet_ids
  log_group_id = module.monitoring.log_group_id
  sg_id = module.network.sg_id
  enable_gpu = var.enable_gpu
  cpu_min = 1
  k8s_version = var.k8s_version
}
module "storage" {
  source = "../../modules/storage"
  bucket = var.artifact_bucket
  folder_id = var.folder_id
}
module "monitoring" {
  source = "../../modules/monitoring"
  name = "scoring-production"
  folder_id = var.folder_id
}
output "cluster_id" { value = module.kubernetes.cluster_id }
output "artifact_bucket" { value = module.storage.bucket }
