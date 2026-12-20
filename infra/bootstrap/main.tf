terraform {
  required_version = ">= 1.10.0"
  required_providers {
    yandex = { source = "yandex-cloud/yandex" }
  }
}
variable "folder_id" { type = string }
variable "state_bucket" { type = string }
provider "yandex" { folder_id = var.folder_id }
resource "yandex_storage_bucket" "state" {
  bucket = var.state_bucket
  folder_id = var.folder_id
  versioning { enabled = true }
  anonymous_access_flags {
    read = false
    list = false
    config_read = false
  }
  lifecycle { prevent_destroy = true }
}
