// =============================================================================
// qdrant.rs - Qdrant Vector Database Operations
// =============================================================================
//
// This module handles direct communication with Qdrant for:
// - Deleting existing points (by file filter)
// - Upserting new points with embeddings
//
// Key concepts:
// - Direct HTTP connection to localhost:6333 (bypassing Traefik)
// - Point ID generation (deterministic hash)
// - Error handling
//
// Note: Using HTTP REST API directly. The qdrant-client crate uses gRPC
// which has API complexity. We can switch to qdrant-client later once
// the API structure is clarified.
// =============================================================================

use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Point payload stored in Qdrant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PointPayload {
    /// Type of point: "chunk" for document chunks, "tag" for tag entries
    #[serde(rename = "type")]
    pub point_type: String,
    pub file: String,
    pub chunk_index: usize,
    pub text: String,
    pub tags: Vec<String>,
    /// SHA256 hash of the original file content (for change detection)
    pub content_hash: String,
    #[serde(rename = "indexed_at")]
    pub indexed_at: String,
}

/// Sparse vector representation for hybrid search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseVector {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

/// Tag payload stored in Qdrant (for tag points).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TagPayload {
    /// Type of point: always "tag" for tag entries
    #[serde(rename = "type")]
    pub point_type: String,
    /// The tag name
    pub tag: String,
    /// Number of documents using this tag
    pub count: u32,
    /// When the tag was last indexed
    #[serde(rename = "indexed_at")]
    pub indexed_at: String,
}

/// Named vectors for hybrid search (dense + sparse).
#[derive(Debug, Serialize)]
struct NamedVectors {
    #[serde(rename = "dense-vector")]
    dense_vector: Vec<f32>,
    #[serde(rename = "sparse-vector")]
    sparse_vector: SparseVector,
}

/// Point to upsert into Qdrant with named vectors for hybrid search.
#[derive(Debug, Serialize)]
struct Point {
    id: u64,
    vector: NamedVectors,
    payload: PointPayload,
}

/// Tag point to upsert into Qdrant with named vectors for hybrid search.
#[derive(Debug, Serialize)]
struct TagPoint {
    id: u64,
    vector: NamedVectors,
    payload: TagPayload,
}

/// Request to upsert points.
#[derive(Debug, Serialize)]
struct UpsertRequest {
    points: Vec<Point>,
}

/// Request to upsert tag points.
#[derive(Debug, Serialize)]
struct TagUpsertRequest {
    points: Vec<TagPoint>,
}

/// Request to delete points by filter.
#[derive(Debug, Serialize)]
struct DeleteRequest {
    filter: DeleteFilter,
}

#[derive(Debug, Serialize)]
struct DeleteFilter {
    must: Vec<FilterCondition>,
}

#[derive(Debug, Serialize)]
struct FilterCondition {
    key: String,
    #[serde(rename = "match")]
    match_value: MatchValue,
}

#[derive(Debug, Serialize)]
struct MatchValue {
    value: String,
}

/// Response from Qdrant delete operation.
#[derive(Debug, Deserialize)]
struct DeleteResponse {
    result: DeleteResult,
    #[allow(dead_code)]
    status: String,
}

#[derive(Debug, Deserialize)]
struct DeleteResult {
    #[serde(default)]
    deleted: Option<u32>,
}

/// Response from Qdrant upsert operation.
#[derive(Debug, Deserialize)]
struct UpsertResponse {
    #[allow(dead_code)]
    status: String,
}

/// Request to scroll/query points with filter.
#[derive(Debug, Serialize)]
struct ScrollRequest {
    filter: DeleteFilter,
    limit: u32,
    with_payload: bool,
}

/// Response from Qdrant scroll operation.
#[derive(Debug, Deserialize)]
struct ScrollResponse {
    result: ScrollResult,
}

#[derive(Debug, Deserialize)]
struct ScrollResult {
    points: Vec<ScrollPoint>,
}

#[derive(Debug, Deserialize)]
struct ScrollPoint {
    #[allow(dead_code)]
    id: serde_json::Value,
    payload: PointPayload,
}

/// Client for Qdrant operations using HTTP REST API.
#[derive(Clone)]
pub struct QdrantClient {
    http_client: Client,
    qdrant_url: String,
    collection: String,
}

impl QdrantClient {
    /// Create a new Qdrant client.
    ///
    /// # Arguments
    /// * `qdrant_url` - Base URL for Qdrant API (ignored, we use localhost:6333)
    /// * `collection` - Collection name (e.g., "vault")
    /// * `timeout` - Request timeout
    ///
    /// # Returns
    /// * `Result<Self>` - Configured client or error
    pub fn new(_qdrant_url: String, collection: String, timeout: Duration) -> Result<Self> {
        // Connect directly to localhost:6333 for REST API (bypassing Traefik)
        // This uses the exposed port from docker-compose.yml
        let qdrant_url = "http://127.0.0.1:6333".to_string();

        let http_client = Client::builder()
            .timeout(timeout)
            .connect_timeout(Duration::from_secs(10))
            .build()
            .context("Failed to build HTTP client for Qdrant")?;

        Ok(Self {
            http_client,
            qdrant_url,
            collection,
        })
    }

    /// Delete all points for a given file.
    ///
    /// # Arguments
    /// * `file` - File path to delete points for
    ///
    /// # Returns
    /// * `Result<u32>` - Number of points deleted
    pub async fn delete_file_points(&self, file: &str) -> Result<u32> {
        let url = format!(
            "{}/collections/{}/points/delete",
            self.qdrant_url, self.collection
        );

        let request = DeleteRequest {
            filter: DeleteFilter {
                must: vec![FilterCondition {
                    key: "file".to_string(),
                    match_value: MatchValue {
                        value: file.to_string(),
                    },
                }],
            },
        };

        let response = self
            .http_client
            .post(&url)
            .json(&request)
            .send()
            .await
            .context(format!("Failed to send delete request to Qdrant at {}", url))?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            // If collection doesn't exist or no points match, that's fine
            if status.as_u16() == 404 || error_text.contains("doesn't exist") || error_text.contains("not found") {
                return Ok(0);
            }
            anyhow::bail!("Qdrant delete error {}: {}", status.as_u16(), error_text);
        }

        let delete_response: DeleteResponse = response
            .json()
            .await
            .context("Failed to parse delete response from Qdrant")?;

        Ok(delete_response.result.deleted.unwrap_or(0))
    }

    /// Query for existing points of a file and return the stored content hash.
    ///
    /// This is used to detect if a file has changed since last ingestion.
    /// Returns `None` if no points exist for the file.
    ///
    /// # Arguments
    /// * `file` - File path to query
    ///
    /// # Returns
    /// * `Result<Option<String>>` - The content hash if found, or None
    pub async fn get_file_hash(&self, file: &str) -> Result<Option<String>> {
        let url = format!(
            "{}/collections/{}/points/scroll",
            self.qdrant_url, self.collection
        );

        let request = ScrollRequest {
            filter: DeleteFilter {
                must: vec![FilterCondition {
                    key: "file".to_string(),
                    match_value: MatchValue {
                        value: file.to_string(),
                    },
                }],
            },
            limit: 1, // We only need one point to get the hash
            with_payload: true,
        };

        let response = self
            .http_client
            .post(&url)
            .json(&request)
            .send()
            .await
            .context(format!("Failed to send scroll request to Qdrant at {}", url))?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            // If collection doesn't exist, return None (no hash found)
            if status.as_u16() == 404 || error_text.contains("doesn't exist") || error_text.contains("not found") {
                return Ok(None);
            }
            anyhow::bail!("Qdrant scroll error {}: {}", status.as_u16(), error_text);
        }

        let scroll_response: ScrollResponse = response
            .json()
            .await
            .context("Failed to parse scroll response from Qdrant")?;

        // Return the hash from the first point if any exist
        Ok(scroll_response
            .result
            .points
            .first()
            .map(|p| p.payload.content_hash.clone()))
    }

    /// Upsert points into Qdrant with hybrid search support (dense + sparse vectors).
    ///
    /// This function upserts ALL points in a single batch request to Qdrant.
    /// Qdrant supports batch upserts, so all chunks will be stored atomically.
    ///
    /// # Arguments
    /// * `points` - Vector of (dense_embedding, sparse_vector, payload) tuples to upsert
    ///
    /// # Returns
    /// * `Result<()>` - Success or error
    pub async fn upsert_points(
        &self,
        points: Vec<(Vec<f32>, SparseVector, PointPayload)>,
    ) -> Result<()> {
        if points.is_empty() {
            return Ok(());
        }

        let url = format!(
            "{}/collections/{}/points",
            self.qdrant_url, self.collection
        );

        // Convert all points to Qdrant format with named vectors
        let qdrant_points: Vec<Point> = points
            .into_iter()
            .map(|(dense_vector, sparse_vector, payload)| {
                let point_id = generate_point_id(&payload.file, payload.chunk_index);
                Point {
                    id: point_id,
                    vector: NamedVectors {
                        dense_vector,
                        sparse_vector,
                    },
                    payload,
                }
            })
            .collect();

        // Validate we have points to upsert
        if qdrant_points.is_empty() {
            anyhow::bail!("No points to upsert after conversion");
        }

        let request = UpsertRequest {
            points: qdrant_points,
        };

        let response = self
            .http_client
            .put(&url)
            .json(&request)
            .send()
            .await
            .context(format!("Failed to send upsert request to Qdrant at {}", url))?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            anyhow::bail!(
                "Qdrant upsert error {} at {}: {}",
                status.as_u16(),
                url,
                error_text
            );
        }

        let _upsert_response: UpsertResponse = response
            .json()
            .await
            .context("Failed to parse upsert response from Qdrant")?;

        Ok(())
    }

    /// Upsert tag points into Qdrant with hybrid search support (dense + sparse vectors).
    ///
    /// This function upserts ALL tag points in a single batch request to Qdrant.
    /// Tags are stored with `type: "tag"` to distinguish them from document chunks.
    ///
    /// # Arguments
    /// * `tags` - Vector of (tag_name, dense_embedding, sparse_vector, count) tuples to upsert
    ///
    /// # Returns
    /// * `Result<()>` - Success or error
    pub async fn upsert_tag_points(
        &self,
        tags: Vec<(String, Vec<f32>, SparseVector, u32)>,
    ) -> Result<()> {
        if tags.is_empty() {
            return Ok(());
        }

        let url = format!(
            "{}/collections/{}/points",
            self.qdrant_url, self.collection
        );

        let now = chrono::Utc::now().to_rfc3339();

        // Convert all tags to Qdrant format with named vectors
        let qdrant_points: Vec<TagPoint> = tags
            .into_iter()
            .map(|(tag_name, dense_vector, sparse_vector, count)| {
                let point_id = generate_tag_point_id(&tag_name);
                TagPoint {
                    id: point_id,
                    vector: NamedVectors {
                        dense_vector,
                        sparse_vector,
                    },
                    payload: TagPayload {
                        point_type: "tag".to_string(),
                        tag: tag_name,
                        count,
                        indexed_at: now.clone(),
                    },
                }
            })
            .collect();

        let request = TagUpsertRequest {
            points: qdrant_points,
        };

        let response = self
            .http_client
            .put(&url)
            .json(&request)
            .send()
            .await
            .context(format!("Failed to send tag upsert request to Qdrant at {}", url))?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            anyhow::bail!(
                "Qdrant tag upsert error {} at {}: {}",
                status.as_u16(),
                url,
                error_text
            );
        }

        let _upsert_response: UpsertResponse = response
            .json()
            .await
            .context("Failed to parse tag upsert response from Qdrant")?;

        Ok(())
    }
}

/// Generate a deterministic point ID from tag name.
///
/// Uses a simple hash function (djb2) to create a reproducible u64 ID.
/// Prefixes with "tag_" to avoid collisions with chunk IDs.
///
/// # Arguments
/// * `tag` - Tag name
///
/// # Returns
/// * `u64` - Point ID
fn generate_tag_point_id(tag: &str) -> u64 {
    // Simple hash function (djb2)
    let mut hash: u64 = 5381;
    let combined = format!("tag_{}", tag.to_lowercase());
    for byte in combined.bytes() {
        hash = hash.wrapping_mul(33).wrapping_add(byte as u64);
    }
    hash
}

/// Generate a deterministic point ID from file path and chunk index.
///
/// Uses a simple hash function (djb2) to create a reproducible u64 ID.
/// Qdrant accepts either unsigned integers or valid UUIDs as point IDs.
///
/// # Arguments
/// * `file` - File path
/// * `chunk_index` - Chunk index
///
/// # Returns
/// * `u64` - Point ID
fn generate_point_id(file: &str, chunk_index: usize) -> u64 {
    // Simple hash function (djb2)
    let mut hash: u64 = 5381;
    let combined = format!("{}_{}", file, chunk_index);
    for byte in combined.bytes() {
        hash = hash.wrapping_mul(33).wrapping_add(byte as u64);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_point_id_generation() {
        let id1 = generate_point_id("test.md", 0);
        let id2 = generate_point_id("test.md", 0);
        let id3 = generate_point_id("test.md", 1);

        // Same file and index should produce same ID
        assert_eq!(id1, id2);

        // Different index should produce different ID
        assert_ne!(id1, id3);

        // Should be a valid u64
        assert!(id1 > 0);
    }
}
