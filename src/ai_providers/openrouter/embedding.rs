// =============================================================================
// openrouter/embedding.rs - OpenRouter Embedding Provider
// =============================================================================
//
// This module implements the EmbeddingProvider trait for OpenRouter.
// It uses OpenRouter's OpenAI-compatible embeddings API.
//
// Key concepts:
// - OpenAI-compatible API format
// - Bearer token authentication
// - Dimension reduction support (if available)
// =============================================================================

use crate::ai_providers::traits::EmbeddingProvider;
use crate::config::DEFAULT_OPENROUTER_EMBEDDING_MODEL;
use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

// =============================================================================
// OpenRouter API Constants
// =============================================================================

/// OpenRouter API base URL
const OPENROUTER_API_URL: &str = "https://openrouter.ai/api/v1";

// =============================================================================
// Request/Response Types for OpenRouter Embeddings API
// =============================================================================

/// Request payload for OpenRouter embeddings API (OpenAI-compatible).
#[derive(Debug, Serialize)]
struct EmbeddingRequest {
    model: String,
    input: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<usize>,
}

/// Response from OpenRouter embeddings API.
#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingData>,
}

/// A single embedding in the response.
#[derive(Debug, Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
}

// =============================================================================
// OpenRouter Embedding Provider
// =============================================================================

/// Embedding provider implementation for OpenRouter.
#[derive(Clone)]
pub struct OpenRouterEmbeddingProvider {
    /// HTTP client for API requests
    http_client: Client,
    
    /// OpenRouter API key
    api_key: String,
    
    /// Model name for embeddings
    model: String,
    
    /// Target embedding dimensions (for dimension reduction if supported)
    dimensions: Option<usize>,
    
    /// Maximum number of retries for transient errors
    max_retries: u32,
}

/// Default retry count if not specified
const DEFAULT_MAX_RETRIES: u32 = 5;

impl OpenRouterEmbeddingProvider {
    /// Create a new OpenRouter embedding provider.
    ///
    /// # Arguments
    /// * `api_key` - OpenRouter API key
    /// * `model` - Model name (e.g., "openai/text-embedding-3-small")
    /// * `dimensions` - Target embedding dimensions (for dimension reduction)
    /// * `timeout` - Request timeout
    /// * `max_retries` - Maximum retries for transient errors (default: 5)
    ///
    /// # Returns
    /// * `Result<Self>` - Configured provider or error
    pub fn new(
        api_key: String,
        model: Option<String>,
        dimensions: Option<usize>,
        timeout: Duration,
        max_retries: Option<u32>,
    ) -> Result<Self> {
        if api_key.is_empty() {
            anyhow::bail!("OpenRouter API key is required");
        }

        let http_client = Client::builder()
            .timeout(timeout)
            .connect_timeout(Duration::from_secs(10))
            .build()
            .context("Failed to build HTTP client for OpenRouter embeddings")?;

        let model = model.unwrap_or_else(|| DEFAULT_OPENROUTER_EMBEDDING_MODEL.to_string());

        Ok(Self {
            http_client,
            api_key,
            model,
            dimensions,
            max_retries: max_retries.unwrap_or(DEFAULT_MAX_RETRIES),
        })
    }
}

/// Base delay between retries (exponential backoff)
const RETRY_BASE_DELAY_MS: u64 = 1000;

#[async_trait]
impl EmbeddingProvider for OpenRouterEmbeddingProvider {
    async fn generate_embedding(&self, text: &str) -> Result<Vec<f32>> {
        let url = format!("{}/embeddings", OPENROUTER_API_URL);
        
        let request = EmbeddingRequest {
            model: self.model.clone(),
            input: text.to_string(),
            dimensions: self.dimensions,
        };

        let mut last_error: Option<anyhow::Error> = None;
        let max_attempts = self.max_retries + 1; // +1 for initial attempt
        
        for attempt in 0..max_attempts {
            if attempt > 0 {
                // Exponential backoff: 1s, 2s, 4s, 8s, 16s (capped at 16s)
                let delay = RETRY_BASE_DELAY_MS * (1 << (attempt - 1).min(4));
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }

            let response = match self
                .http_client
                .post(&url)
                .header("Authorization", format!("Bearer {}", self.api_key))
                .header("Content-Type", "application/json")
                .header("HTTP-Referer", "https://github.com/rag-ingestion")
                .header("X-Title", "RAG Ingestion Tool")
                .json(&request)
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    last_error = Some(anyhow::anyhow!("Failed to send request: {}", e));
                    continue; // Retry on network errors
                }
            };

            let status = response.status();
            
            // Get the raw response text first for better error reporting
            let response_text = match response.text().await {
                Ok(t) => t,
                Err(e) => {
                    last_error = Some(anyhow::anyhow!("Failed to read response body: {}", e));
                    continue; // Retry on read errors
                }
            };
            
            if status.is_server_error() {
                // 5xx errors are transient - retry
                last_error = Some(anyhow::anyhow!(
                    "OpenRouter embedding API error {} (attempt {}/{}): {}",
                    status.as_u16(),
                    attempt + 1,
                    max_attempts,
                    response_text
                ));
                continue;
            }
            
            if status.as_u16() == 429 {
                // Rate limit - retry with longer delay
                last_error = Some(anyhow::anyhow!(
                    "OpenRouter rate limit hit (attempt {}/{})",
                    attempt + 1,
                    max_attempts
                ));
                continue;
            }
            
            if !status.is_success() {
                // Client errors (4xx except 429) - don't retry
                anyhow::bail!("OpenRouter embedding API error {}: {}", status.as_u16(), response_text);
            }

            // Try to parse the response, with detailed error message on failure
            let embedding_response: EmbeddingResponse = serde_json::from_str(&response_text)
                .with_context(|| {
                    format!(
                        "Failed to parse embedding response from OpenRouter. Status: {}, Response: {}",
                        status.as_u16(),
                        if response_text.len() > 500 {
                            format!("{}... (truncated)", &response_text[..500])
                        } else {
                            response_text.clone()
                        }
                    )
                })?;

            // Get the first embedding from the response
            let embedding = embedding_response
                .data
                .first()
                .map(|d| d.embedding.clone())
                .ok_or_else(|| anyhow::anyhow!("OpenRouter returned empty embedding data"))?;

            return Ok(embedding);
        }

        // All retries exhausted
        Err(last_error.unwrap_or_else(|| anyhow::anyhow!("Unknown error after {} attempts", max_attempts)))
    }

    fn provider_name(&self) -> &'static str {
        "OpenRouter"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_model() {
        assert_eq!(DEFAULT_OPENROUTER_EMBEDDING_MODEL, "openai/text-embedding-3-small");
    }

    #[test]
    fn test_provider_requires_api_key() {
        let result = OpenRouterEmbeddingProvider::new(
            "".to_string(),
            None,
            None,
            Duration::from_secs(30),
            None,
        );
        assert!(result.is_err());
    }
}
