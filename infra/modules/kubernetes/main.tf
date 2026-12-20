terraform {
  required_providers {
    yandex = { source = "yandex-cloud/yandex" }
  }
}
variable "name" { type = string }
variable "folder_id" { type = string }
variable "zone" { type = string }
variable "network_id" { type = string }
variable "subnet_ids" { type = map(string) }
variable "log_group_id" { type = string }
variable "sg_id" { type = string }
variable "enable_gpu" { type = bool }
variable "cpu_min" { type = number }
variable "k8s_version" { type = string }
resource "yandex_iam_service_account" "cluster" {
  name = "${var.name}-cluster"
}
resource "yandex_iam_service_account" "nodes" {
  name = "${var.name}-nodes"
}
resource "yandex_resourcemanager_folder_iam_member" "cluster" {
  for_each = toset(["k8s.clusters.agent", "vpc.publicAdmin", "load-balancer.admin", "kms.keys.encrypterDecrypter", "logging.writer"])
  folder_id = var.folder_id
  role = each.value
  member = "serviceAccount:${yandex_iam_service_account.cluster.id}"
}
resource "yandex_resourcemanager_folder_iam_member" "nodes" {
  folder_id = var.folder_id
  role = "container-registry.images.puller"
  member = "serviceAccount:${yandex_iam_service_account.nodes.id}"
}
resource "yandex_kms_symmetric_key" "secrets" {
  name = "${var.name}-secrets"
  default_algorithm = "AES_256"
  rotation_period = "8760h"
}
resource "yandex_kubernetes_cluster" "main" {
  name = var.name
  network_id = var.network_id
  cluster_ipv4_range = "10.96.0.0/16"
  service_ipv4_range = "10.112.0.0/16"
  network_policy_provider = "CALICO"
  master {
    version = var.k8s_version
    public_ip = true
    security_group_ids = [var.sg_id]
    dynamic "master_location" {
      for_each = var.subnet_ids
      content {
        zone = master_location.key
        subnet_id = master_location.value
      }
    }
    master_logging {
      enabled = true
      log_group_id = var.log_group_id
      audit_enabled = true
      events_enabled = true
      kube_apiserver_enabled = true
      cluster_autoscaler_enabled = true
    }
  }
  service_account_id = yandex_iam_service_account.cluster.id
  node_service_account_id = yandex_iam_service_account.nodes.id
  kms_provider { key_id = yandex_kms_symmetric_key.secrets.id }
  depends_on = [yandex_resourcemanager_folder_iam_member.cluster, yandex_resourcemanager_folder_iam_member.nodes]
}
resource "yandex_kubernetes_node_group" "cpu" {
  for_each = var.subnet_ids
  cluster_id = yandex_kubernetes_cluster.main.id
  name = "${var.name}-cpu-${each.key}"
  version = var.k8s_version
  node_labels = { workload = "cpu" }
  instance_template {
    platform_id = "standard-v3"
    network_interface {
      subnet_ids = [each.value]
      security_group_ids = [var.sg_id]
      nat = true
    }
    resources {
      cores = 4
      memory = 8
    }
    boot_disk {
      type = "network-ssd"
      size = 64
    }
    container_runtime { type = "containerd" }
  }
  scale_policy {
    auto_scale {
      min = var.cpu_min
      max = 3
      initial = var.cpu_min
    }
  }
  allocation_policy { 
    location { 
      zone = each.key 
      }
  }
}
resource "yandex_kubernetes_node_group" "gpu" {
  count = var.enable_gpu ? 1 : 0
  cluster_id = yandex_kubernetes_cluster.main.id
  name = "${var.name}-gpu"
  version = var.k8s_version
  node_labels = { workload = "gpu" }
  node_taints = ["nvidia.com/gpu=true:NoSchedule"]
  instance_template {
    platform_id = "gpu-standard-v3"
    resources {
      cores = 8
      memory = 96
      gpus = 1
    }
    gpu_settings { gpu_environment = "runc_drivers_cuda" }
    network_interface {
      subnet_ids = [var.subnet_ids[var.zone]]
      security_group_ids = [var.sg_id]
      nat = true
    }
    boot_disk {
      type = "network-ssd"
      size = 100
    }
    container_runtime { type = "containerd" }
  }
  scale_policy {
    fixed_scale { size = 1 }
  }
  allocation_policy { 
    location { 
      zone = var.zone 
      }
  }
}
output "cluster_id" { value = yandex_kubernetes_cluster.main.id }
