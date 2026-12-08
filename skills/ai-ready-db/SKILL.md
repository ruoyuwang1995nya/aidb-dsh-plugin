---
name: ai-ready-db
description: 将 VASP DFT 计算结果（vasprun.xml）写入统一 PostgreSQL 材料数据库，并按化学式、元素、泛函等条件查询、查看详情和导出 extxyz / POSCAR。
---

# AIDB 材料计算数据库操作指引

数据库由平台统一连接 PostgreSQL，**无需手动 bind**，直接使用以下 4 个工具即可：

## 1. 写入 DFT 计算结果：`aidb_archive`
* **单目录写入**：`aidb_archive({"directory": "runs/si_01"})`（目录内含 `vasprun.xml` 或 `vasprun.xml.gz` 即可，不强制要求 `OUTCAR`）。
* **批量写入（推荐）**：
  * 传入父目录自动递归扫描：`aidb_archive({"parent_directory": "runs/si_batch"})`（也可直接传 `directory`，若该目录本身不含 `vasprun.xml` 会自动按父目录扫描，单批最多 100 个子目录）；
  * 或显式指定目录列表：`aidb_archive({"directories": ["runs/si_01", "runs/si_02"]})`。
* 工具会自动校验电子收敛及晶胞/坐标/能量/受力/应力合法性，按计算口径（`bulk_base_pbe` / `bulk_dft_u_archive` / `pbe_d3_archive` / `special_settings_archive`）自动路由写入 PostgreSQL 并幂等去重（重复归档返回 `existing`）。

## 2. 查询记录：`aidb_query`
* 查看最近记录（无筛选条件）：`aidb_query({"conditions": {"limit": 20}})`
* 按条件筛选：`aidb_query({"conditions": {"formula": "Si", "functional": "PBE", "limit": 20}})`
* 支持条件：`record_id`、`formula`、`elements`、`formulas`、`functional`、`calculation_type`、`source_dataset`、`source_id`、`domain`、`has_hubbard_u`、`has_forces`、`has_stress`、`allow_dft_u`、`tags`、`prototypes`、`limit`。

## 3. 查看单条完整详情：`aidb_detail`
* `aidb_detail({"record_id": "<record_id>"})`
* 实时从 PostgreSQL 读取完整结构、能量（`eV/cell`）、逐原子力（`eV/Å`）、应力、计算参数（INCAR/KPOINTS/POTCAR）与来源指纹。

## 4. 导出结构与标签：`aidb_export`
* `aidb_export({"record_id": "<record_id>", "formats": ["extxyz", "poscar"]})`
* 导出结果保存在当前工作区，可直接用于下游建模、MLFF 训练或结构可视化。
