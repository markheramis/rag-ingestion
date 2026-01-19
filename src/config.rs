// config.rs - Configuration Loading and Resolution

use crate::ai_providers::AiProvider;
use crate::types::IngestConfig;
use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Duration;

// Environment Variable Names
const ENV_VAULT_PATH: &str = "INGEST_VAULT_PATH";
const ENV_OLLAMA_URL: &str = "INGEST_OLLAMA_URL";
const ENV_OLLAMA_MODEL: &str = "INGEST_OLLAMA_MODEL";
const ENV_CHUNKING_MODEL: &str = "INGEST_CHUNKING_MODEL";
const ENV_QDRANT_URL: &str = "INGEST_QDRANT_URL";
const ENV_QDRANT_COLLECTION: &str = "INGEST_QDRANT_COLLECTION";
const ENV_TIMEOUT: &str = "INGEST_TIMEOUT";
const ENV_LLM_PROVIDER: &str = "INGEST_LLM_PROVIDER";
const ENV_EMBEDDING_PROVIDER: &str = "INGEST_EMBEDDING_PROVIDER";
const ENV_OPENROUTER_API_KEY: &str = "INGEST_OPENROUTER_API_KEY";
const ENV_OPENROUTER_MODEL: &str = "INGEST_OPENROUTER_MODEL";
const ENV_OPENROUTER_EMBEDDING_MODEL: &str = "INGEST_OPENROUTER_EMBEDDING_MODEL";
const ENV_OPENROUTER_EMBEDDING_DIMENSIONS: &str = "INGEST_OPENROUTER_EMBEDDING_DIMENSIONS";
const ENV_MAX_RETRIES: &str = "INGEST_MAX_RETRIES";

// Default Values
const DEFAULT_TIMEOUT: u64 = 120;
const DEFAULT_MAX_RETRIES: u32 = 5;
const DEFAULT_OLLAMA_URL: &str = "http://localhost:11434";
const DEFAULT_OLLAMA_MODEL: &str = "mxbai-embed-large";
const DEFAULT_CHUNKING_MODEL: &str = "qwen3:8b";
const DEFAULT_QDRANT_URL: &str = "https://qdrant.docker.localhost";
const DEFAULT_QDRANT_COLLECTION: &str = "vault";
pub const DEFAULT_OPENROUTER_MODEL: &str = "google/gemini-2.0-flash-001";
pub const DEFAULT_OPENROUTER_EMBEDDING_MODEL: &str = "openai/text-embedding-3-small";
// text-embedding-3-small outputs 1536 by default, no dimension reduction needed
const DEFAULT_OPENROUTER_EMBEDDING_DIMENSIONS: usize = 1536;

/// CLI Provider Enum (for Clap)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum CliProvider {
    #[default]
    Ollama,
    Openrouter,
}

impl From<CliProvider> for AiProvider {
    fn from(cli: CliProvider) -> Self {
        match cli {
            CliProvider::Ollama => AiProvider::Ollama,
            CliProvider::Openrouter => AiProvider::OpenRouter,
        }
    }
}

/// CLI Arguments
#[derive(Parser, Debug)]
#[command(name = "ingest-vault")]
#[command(author, version, about, long_about = None)]
pub struct Args {
    #[arg(short = 'p', long)]
    pub path: Option<PathBuf>,

    #[arg(short = 'v', long, hide = true)]
    pub vault: Option<PathBuf>,

    #[arg(long)]
    pub ollama_url: Option<String>,

    #[arg(long)]
    pub ollama_model: Option<String>,

    #[arg(long)]
    pub chunking_model: Option<String>,

    #[arg(long)]
    pub qdrant_url: Option<String>,

    #[arg(long)]
    pub qdrant_collection: Option<String>,

    #[arg(short, long)]
    pub timeout: Option<u64>,

    #[arg(long)]
    pub dry_run: bool,

    #[arg(short = 'y', long)]
    pub yes: bool,

    #[arg(long)]
    pub verbose: bool,

    #[arg(long, value_enum)]
    pub llm_provider: Option<CliProvider>,

    #[arg(long, value_enum)]
    pub embedding_provider: Option<CliProvider>,

    #[arg(long)]
    pub openrouter_api_key: Option<String>,

    #[arg(long)]
    pub openrouter_model: Option<String>,

    #[arg(long)]
    pub openrouter_embedding_model: Option<String>,

    #[arg(long)]
    pub openrouter_embedding_dimensions: Option<usize>,

    /// Skip tag indexing (don't create tag points for auto-detection)
    #[arg(long)]
    pub skip_tags: bool,

    /// Maximum retries for transient API errors (default: 5)
    #[arg(long)]
    pub max_retries: Option<u32>,
}

/// Load configuration from CLI arguments, environment variables, and prompts.
pub fn load_config() -> Result<(IngestConfig, bool, bool)> {
    let _ = dotenvy::dotenv();
    let args = Args::parse();

    let input_path = args.path.or(args.vault);
    let vault_path = resolve_vault_path(input_path)?;

    let ollama_url = if args.dry_run { String::new() } else { resolve_ollama_url(args.ollama_url)? };
    let ollama_model = if args.dry_run { String::new() } else { resolve_ollama_model(args.ollama_model)? };
    let ollama_chunking_model = if args.dry_run { String::new() } else { resolve_chunking_model(args.chunking_model)? };
    let qdrant_url = if args.dry_run { String::new() } else { resolve_qdrant_url(args.qdrant_url)? };
    let qdrant_collection = if args.dry_run { String::new() } else { resolve_qdrant_collection(args.qdrant_collection)? };

    let timeout = resolve_timeout(args.timeout);

    let llm_provider = resolve_llm_provider(args.llm_provider);
    let embedding_provider = resolve_embedding_provider(args.embedding_provider);
    let openrouter_api_key = resolve_openrouter_api_key(args.openrouter_api_key);
    let openrouter_model = resolve_openrouter_model(args.openrouter_model);
    let openrouter_embedding_model = resolve_openrouter_embedding_model(args.openrouter_embedding_model);
    let openrouter_embedding_dimensions = resolve_openrouter_embedding_dimensions(args.openrouter_embedding_dimensions);
    let max_retries = resolve_max_retries(args.max_retries);

    let config = IngestConfig {
        vault_path,
        ollama_url,
        ollama_model,
        ollama_chunking_model,
        qdrant_url,
        qdrant_collection,
        timeout: Duration::from_secs(timeout),
        dry_run: args.dry_run,
        llm_provider,
        embedding_provider,
        openrouter_api_key,
        openrouter_model,
        openrouter_embedding_model,
        openrouter_embedding_dimensions,
        skip_tags: args.skip_tags,
        max_retries,
    };

    Ok((config, args.yes, args.verbose))
}

fn resolve_vault_path(arg_value: Option<PathBuf>) -> Result<PathBuf> {
    let path = if let Some(path) = arg_value {
        path
    } else if let Ok(env_path) = env::var(ENV_VAULT_PATH) {
        if !env_path.is_empty() { PathBuf::from(env_path) } else { prompt_vault_path()? }
    } else {
        prompt_vault_path()?
    };

    let expanded = if path.starts_with("~") {
        dirs::home_dir().context("Could not determine home directory")?.join(path.strip_prefix("~").unwrap())
    } else {
        path
    };

    expanded.canonicalize().with_context(|| format!("Invalid vault path: {}", expanded.display()))
}

fn prompt_vault_path() -> Result<PathBuf> {
    print!("Enter the path to your vault or .md file: ");
    io::stdout().flush()?;
    let mut input = String::new();
    io::stdin().read_line(&mut input)?;
    Ok(PathBuf::from(input.trim()))
}

fn resolve_ollama_url(arg_value: Option<String>) -> Result<String> {
    if let Some(url) = arg_value { return Ok(url); }
    if let Ok(env_url) = env::var(ENV_OLLAMA_URL) { if !env_url.is_empty() { return Ok(env_url); } }
    Ok(DEFAULT_OLLAMA_URL.to_string())
}

fn resolve_ollama_model(arg_value: Option<String>) -> Result<String> {
    if let Some(model) = arg_value { return Ok(model); }
    if let Ok(env_model) = env::var(ENV_OLLAMA_MODEL) { if !env_model.is_empty() { return Ok(env_model); } }
    Ok(DEFAULT_OLLAMA_MODEL.to_string())
}

fn resolve_qdrant_url(arg_value: Option<String>) -> Result<String> {
    if let Some(url) = arg_value { return Ok(url); }
    if let Ok(env_url) = env::var(ENV_QDRANT_URL) { if !env_url.is_empty() { return Ok(env_url); } }
    Ok(DEFAULT_QDRANT_URL.to_string())
}

fn resolve_qdrant_collection(arg_value: Option<String>) -> Result<String> {
    if let Some(collection) = arg_value { return Ok(collection); }
    if let Ok(env_collection) = env::var(ENV_QDRANT_COLLECTION) { if !env_collection.is_empty() { return Ok(env_collection); } }
    Ok(DEFAULT_QDRANT_COLLECTION.to_string())
}

fn resolve_chunking_model(arg_value: Option<String>) -> Result<String> {
    if let Some(model) = arg_value { return Ok(model); }
    if let Ok(env_model) = env::var(ENV_CHUNKING_MODEL) { if !env_model.is_empty() { return Ok(env_model); } }
    Ok(DEFAULT_CHUNKING_MODEL.to_string())
}

fn resolve_timeout(arg_value: Option<u64>) -> u64 {
    if let Some(timeout) = arg_value { return timeout; }
    if let Ok(env_timeout) = env::var(ENV_TIMEOUT) { if let Ok(timeout) = env_timeout.parse::<u64>() { return timeout; } }
    DEFAULT_TIMEOUT
}

fn resolve_llm_provider(arg_value: Option<CliProvider>) -> AiProvider {
    if let Some(provider) = arg_value { return provider.into(); }
    if let Ok(env_provider) = env::var(ENV_LLM_PROVIDER) { if !env_provider.is_empty() { if let Ok(provider) = env_provider.parse::<AiProvider>() { return provider; } } }
    AiProvider::Ollama
}

fn resolve_embedding_provider(arg_value: Option<CliProvider>) -> AiProvider {
    if let Some(provider) = arg_value { return provider.into(); }
    if let Ok(env_provider) = env::var(ENV_EMBEDDING_PROVIDER) { if !env_provider.is_empty() { if let Ok(provider) = env_provider.parse::<AiProvider>() { return provider; } } }
    AiProvider::Ollama
}

fn resolve_openrouter_api_key(arg_value: Option<String>) -> Option<String> {
    if let Some(key) = arg_value { if !key.is_empty() { return Some(key); } }
    if let Ok(env_key) = env::var(ENV_OPENROUTER_API_KEY) { if !env_key.is_empty() { return Some(env_key); } }
    None
}

fn resolve_openrouter_model(arg_value: Option<String>) -> Option<String> {
    if let Some(model) = arg_value { if !model.is_empty() { return Some(model); } }
    if let Ok(env_model) = env::var(ENV_OPENROUTER_MODEL) { if !env_model.is_empty() { return Some(env_model); } }
    Some(DEFAULT_OPENROUTER_MODEL.to_string())
}

fn resolve_openrouter_embedding_model(arg_value: Option<String>) -> Option<String> {
    if let Some(model) = arg_value { if !model.is_empty() { return Some(model); } }
    if let Ok(env_model) = env::var(ENV_OPENROUTER_EMBEDDING_MODEL) { if !env_model.is_empty() { return Some(env_model); } }
    Some(DEFAULT_OPENROUTER_EMBEDDING_MODEL.to_string())
}

fn resolve_openrouter_embedding_dimensions(arg_value: Option<usize>) -> Option<usize> {
    if let Some(dims) = arg_value { return Some(dims); }
    if let Ok(env_dims) = env::var(ENV_OPENROUTER_EMBEDDING_DIMENSIONS) { if let Ok(dims) = env_dims.parse::<usize>() { return Some(dims); } }
    Some(DEFAULT_OPENROUTER_EMBEDDING_DIMENSIONS)
}

fn resolve_max_retries(arg_value: Option<u32>) -> u32 {
    if let Some(retries) = arg_value { return retries; }
    if let Ok(env_retries) = env::var(ENV_MAX_RETRIES) { if let Ok(retries) = env_retries.parse::<u32>() { return retries; } }
    DEFAULT_MAX_RETRIES
}
