// =============================================================================
// openrouter/llm.rs - OpenRouter LLM Provider for Semantic Chunking
// =============================================================================
//
// This module implements the LLMProvider trait for OpenRouter.
// It uses OpenRouter's OpenAI-compatible chat completions API.
//
// Key concepts:
// - OpenAI-compatible API format
// - Bearer token authentication
// - Rate limiting handling
// =============================================================================

use crate::ai_providers::traits::{ChunkAnalysis, ChunkAnalysisResult, LlmProvider};
use crate::config::DEFAULT_OPENROUTER_MODEL;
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
// Request/Response Types for OpenRouter Chat API
// =============================================================================

/// Request payload for OpenRouter chat completions API (OpenAI-compatible).
#[derive(Debug, Serialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
}

/// Response format specification.
#[derive(Debug, Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    format_type: String,
}

/// A single message in the chat conversation.
#[derive(Debug, Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

/// Response from OpenRouter chat completions API.
#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<Choice>,
}

/// A single choice in the response.
#[derive(Debug, Deserialize)]
struct Choice {
    message: ResponseMessage,
}

/// The message content in the response.
#[derive(Debug, Deserialize)]
struct ResponseMessage {
    content: String,
}

// =============================================================================
// OpenRouter LLM Provider
// =============================================================================

/// LLM provider implementation for OpenRouter.
#[derive(Clone)]
pub struct OpenRouterLlmProvider {
    /// HTTP client for API requests
    http_client: Client,
    
    /// OpenRouter API key
    api_key: String,
    
    /// Model name for chunking analysis
    model: String,
}

impl OpenRouterLlmProvider {
    /// Create a new OpenRouter LLM provider.
    ///
    /// # Arguments
    /// * `api_key` - OpenRouter API key
    /// * `model` - Model name (e.g., "qwen/qwen-2.5-7b-instruct:free")
    /// * `timeout` - Request timeout
    ///
    /// # Returns
    /// * `Result<Self>` - Configured provider or error
    pub fn new(api_key: String, model: Option<String>, timeout: Duration) -> Result<Self> {
        if api_key.is_empty() {
            anyhow::bail!("OpenRouter API key is required");
        }

        let http_client = Client::builder()
            .timeout(timeout)
            .connect_timeout(Duration::from_secs(10))
            .build()
            .context("Failed to build HTTP client for OpenRouter LLM")?;

        let model = model.unwrap_or_else(|| DEFAULT_OPENROUTER_MODEL.to_string());

        Ok(Self {
            http_client,
            api_key,
            model,
        })
    }

    /// Build the system and user prompts for semantic chunking.
    fn build_chunking_prompts(&self, text: &str, max_chunk_size: usize) -> (String, String) {
        let system_prompt = format!(
            r#"You are a document chunking assistant for RAG (Retrieval-Augmented Generation) systems.
Your task: Split documents into semantic chunks that preserve meaning and context.

CHUNKING GUIDELINES:
1. Each chunk should be a complete, self-contained unit of information
2. Maximum chunk size: {} characters
3. Prefer natural boundaries:
   - Markdown headings (# ## ### #### ######)
   - Paragraph breaks (double newline)
   - End of code blocks (```)
   - End of lists
4. NEVER split in the middle of:
   - A sentence
   - A code block
   - A table row
   - A list item
5. Include enough context in each chunk for it to be understood independently
6. Maintain the EXACT text from the original document - do not modify, summarize, or paraphrase

OUTPUT FORMAT:
Return ONLY a JSON object with a "chunks" array containing the actual text of each chunk:
{{"chunks": ["chunk 1 text here...", "chunk 2 text here..."]}}"#,
            max_chunk_size
        );

        let user_prompt = format!(
            "Split the following document into semantic chunks:\n\n{}",
            text
        );

        (system_prompt, user_prompt)
    }

    /// Validate that chunks are sensible.
    fn validate_chunks(&self, analysis: &ChunkAnalysis) -> Result<()> {
        if analysis.chunks.is_empty() {
            anyhow::bail!("OpenRouter LLM returned no chunks");
        }

        for (i, chunk) in analysis.chunks.iter().enumerate() {
            if chunk.trim().is_empty() {
                anyhow::bail!("OpenRouter LLM: Chunk {} is empty", i);
            }
        }

        Ok(())
    }
}

#[async_trait]
impl LlmProvider for OpenRouterLlmProvider {
    async fn analyze_chunks(
        &self,
        text: &str,
        max_chunk_size: usize,
    ) -> Result<ChunkAnalysisResult> {
        let url = format!("{}/chat/completions", OPENROUTER_API_URL);
        
        // Build the system and user prompts
        let (system_prompt, user_prompt) = self.build_chunking_prompts(text, max_chunk_size);
        
        let request = ChatCompletionRequest {
            model: self.model.clone(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: system_prompt,
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: user_prompt,
                },
            ],
            response_format: Some(ResponseFormat {
                format_type: "json_object".to_string(),
            }),
        };

        let response = self
            .http_client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .header("HTTP-Referer", "https://github.com/rag-ingestion")
            .header("X-Title", "RAG Ingestion Tool")
            .json(&request)
            .send()
            .await
            .context("Failed to send chunking request to OpenRouter")?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            anyhow::bail!("OpenRouter LLM API error {}: {}", status.as_u16(), error_text);
        }

        let chat_response: ChatCompletionResponse = response
            .json()
            .await
            .context("Failed to parse LLM response from OpenRouter")?;

        // Get the first choice's message content
        let raw_response = chat_response
            .choices
            .first()
            .map(|c| c.message.content.clone())
            .ok_or_else(|| anyhow::anyhow!("OpenRouter returned empty choices"))?;

        // Parse the JSON content from the LLM response
        let analysis: ChunkAnalysis = serde_json::from_str(&raw_response)
            .context("Failed to parse chunk analysis JSON from OpenRouter LLM response")?;

        // Validate the chunks
        self.validate_chunks(&analysis)?;

        Ok(ChunkAnalysisResult {
            analysis,
            raw_response,
        })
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
        assert_eq!(DEFAULT_OPENROUTER_MODEL, "qwen/qwen-2.5-7b-instruct:free");
    }

    #[test]
    fn test_provider_requires_api_key() {
        let result = OpenRouterLlmProvider::new(
            "".to_string(),
            None,
            Duration::from_secs(30),
        );
        assert!(result.is_err());
    }
}
