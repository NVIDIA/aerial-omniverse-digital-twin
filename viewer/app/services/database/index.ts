/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Database Services Barrel Export
 */

export type { QueryResult } from "./s3Client";
export {
  s3Client,
  normalizeIcebergNamespace,
  parseIcebergQualifiedName,
  resolveAvailableNamespaceSelection,
  resolveCatalogTableRef,
} from "./s3Client";
