// =============================================================================
// ollama/llm.rs - Ollama LLM Provider for Semantic Chunking
// =============================================================================
//
// This module implements the LLMProvider trait for Ollama.
// It uses Ollama's chat API to split markdown documents into semantic chunks.
//
// Key concepts:
// - Async HTTP requests to Ollama chat API
// - System prompt engineering for semantic chunking
// - Returns actual chunk text (not boundaries) for reliability
// =============================================================================

use crate::ai_providers::traits::{ChunkAnalysis, ChunkAnalysisResult, LlmProvider};
use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

// =============================================================================
// Request/Response Types for Ollama Chat API
// =============================================================================

/// Request payload for Ollama chat API.
#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: bool,
    format: String,
}

/// A single message in the chat conversation.
#[derive(Debug, Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

/// Response from Ollama chat API.
#[derive(Debug, Deserialize)]
struct ChatResponse {
    message: ResponseMessage,
}

/// The message content in the response.
#[derive(Debug, Deserialize)]
struct ResponseMessage {
    content: String,
}

// =============================================================================
// Ollama LLM Provider
// =============================================================================

/// LLM provider implementation for Ollama.
#[derive(Clone)]
pub struct OllamaLlmProvider {
    /// HTTP client for API requests
    http_client: Client,
    
    /// Ollama API base URL
    ollama_url: String,
    
    /// Model name for chunking analysis
    model: String,
}

impl OllamaLlmProvider {
    /// Create a new Ollama LLM provider.
    ///
    /// # Arguments
    /// * `ollama_url` - Base URL for Ollama API (e.g., "http://localhost:11434")
    /// * `model` - Model name for chunking (e.g., "qwen3:8b")
    /// * `timeout` - Request timeout
    ///
    /// # Returns
    /// * `Result<Self>` - Configured provider or error
    pub fn new(ollama_url: String, model: String, timeout: Duration) -> Result<Self> {
        let http_client = Client::builder()
            .timeout(timeout)
            .connect_timeout(Duration::from_secs(10))
            .build()
            .context("Failed to build HTTP client for Ollama LLM")?;

        Ok(Self {
            http_client,
            ollama_url,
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
   - Markdown headings (# ## ###)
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
            anyhow::bail!("Ollama LLM returned no chunks");
        }

        for (i, chunk) in analysis.chunks.iter().enumerate() {
            if chunk.trim().is_empty() {
                anyhow::bail!("Ollama LLM: Chunk {} is empty", i);
            }
        }

        Ok(())
    }
}

#[async_trait]
impl LlmProvider for OllamaLlmProvider {
    async fn analyze_chunks(
        &self,
        text: &str,
        max_chunk_size: usize,
    ) -> Result<ChunkAnalysisResult> {
        let url = format!("{}/api/chat", self.ollama_url);
        
        // Build the system and user prompts
        let (system_prompt, user_prompt) = self.build_chunking_prompts(text, max_chunk_size);
        
        let request = ChatRequest {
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
            stream: false,
            format: "json".to_string(),
        };

        let response = self
            .http_client
            .post(&url)
            .json(&request)
            .send()
            .await
            .context("Failed to send chunking request to Ollama")?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            anyhow::bail!("Ollama LLM API error {}: {}", status.as_u16(), error_text);
        }

        let chat_response: ChatResponse = response
            .json()
            .await
            .context("Failed to parse LLM response from Ollama")?;

        // Store raw response for debugging
        let raw_response = chat_response.message.content.clone();

        // Parse the JSON content from the LLM response
        let analysis: ChunkAnalysis = serde_json::from_str(&chat_response.message.content)
            .context("Failed to parse chunk analysis JSON from Ollama LLM response")?;

        // Validate the chunks
        self.validate_chunks(&analysis)?;

        Ok(ChunkAnalysisResult {
            analysis,
            raw_response,
        })
    }

    fn provider_name(&self) -> &'static str {
        "Ollama"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_analysis_deserialization() {
        let json = r#"{
            "chunks": [
                "This is the first chunk with some content.",
                "This is the second chunk with more content."
            ]
        }"#;
        let analysis: ChunkAnalysis = serde_json::from_str(json).unwrap();
        
        assert_eq!(analysis.chunks.len(), 2);
        assert!(analysis.chunks[0].contains("first chunk"));
        assert!(analysis.chunks[1].contains("second chunk"));
    }
}
