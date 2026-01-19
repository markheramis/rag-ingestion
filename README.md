# ingest-vault

A CLI tool written in Rust for ingesting Obsidian vault markdown files into the RAG system with LLM-based semantic chunking.

## Features

| Feature                  | Description                                           |
|--------------------------|-------------------------------------------------------|
| LLM-Based Chunking       | Semantic chunking using LLM for better accuracy       |
| Multiple AI Providers    | Support for Ollama (local) and OpenRouter (cloud)     |
| Sequential Processing    | Stable processing one file at a time                  |
| Tag Extraction           | Extracts from YAML frontmatter and inline `#hashtags` |
| Connection Pooling       | Efficient HTTP connection reuse                       |
| Graceful Error Handling  | Continues on errors, reports all failures at end      |
| Automatic Retry          | Exponential backoff retry for network errors          |
| Dry Run Mode             | Preview files without actually ingesting              |
| Self-Signed Cert Support | Works with local development SSL certificates         |

## Prerequisites

- **Rust** (1.70+) - Install from [rustup.rs](https://rustup.rs/)
- **Qdrant** collection created with hybrid search support (dense + sparse vectors)
- **Ollama** (default) OR **OpenRouter** API key

### For Ollama (Local - Default)

- Embedding model: `mxbai-embed-large` (1024 dimensions)
- Chunking model: `qwen3:8b` (or other LLM)
- Qdrant collection: `vault-ollama` (1024-dim dense + sparse with IDF)

### For OpenRouter (Cloud - Optional)

- API key from [openrouter.ai](https://openrouter.ai/)
- Default LLM: `google/gemini-2.0-flash-001`
- Default embedding: `openai/text-embedding-3-small` (1536 dimensions)
- Qdrant collection: `vault` (1536-dim dense + sparse with IDF)

## Building

```bash
# Navigate to the script directory
cd script

# Build in release mode (optimized)
cargo build --release

# The binary will be at: target/release/ingest-vault
```

## Usage

### Interactive Mode

```bash
./target/release/ingest-vault
```

The tool will prompt for:

1. **Path** - Your Obsidian vault directory OR a single .md file

### With Arguments

```bash
# Process entire directory
./target/release/ingest-vault --path /path/to/vault

# Process single file (for debugging)
./target/release/ingest-vault --path /path/to/single-file.md
```

### Options

| Option                              | Short | Default                           | Description                                    |
|-------------------------------------|-------|-----------------------------------|------------------------------------------------|
| `--path`                            | `-p`  | (prompt)                          | Path to .md file or vault directory            |
| `--ollama-url`                      |       | `http://localhost:11434`          | Ollama API base URL                            |
| `--ollama-model`                    |       | `mxbai-embed-large`               | Ollama embedding model (1024 dim)              |
| `--chunking-model`                  |       | `qwen3:8b`                        | Ollama LLM model for semantic chunking         |
| `--qdrant-url`                      |       | `https://qdrant.docker.localhost` | Qdrant API base URL                            |
| `--qdrant-collection`               |       | `vault`                           | Qdrant collection name                         |
| `--timeout`                         | `-t`  | `120`                             | Request timeout (seconds)                      |
| `--retries`                         |       | `5`                               | Max retry attempts for network errors          |
| `--retry-delay`                     |       | `1000`                            | Initial retry delay in milliseconds            |
| `--verify-ssl`                      |       | `false`                           | Verify SSL certificates                        |
| `--dry-run`                         |       | `false`                           | List files without ingesting                   |
| `--yes`                             | `-y`  | `false`                           | Skip confirmation prompt                       |
| `--verbose`                         |       | `false`                           | Show debug info (content size, chunks)         |
| `--llm-provider`                    |       | `ollama`                          | AI provider for chunking (ollama/openrouter)   |
| `--embedding-provider`              |       | `ollama`                          | AI provider for embeddings (ollama/openrouter) |
| `--openrouter-api-key`              |       | (none)                            | OpenRouter API key                             |
| `--openrouter-model`                |       | `google/gemini-2.0-flash-001`     | OpenRouter LLM model for chunking              |
| `--openrouter-embedding-model`      |       | `openai/text-embedding-3-small`   | OpenRouter embedding model (1536 dim)          |
| `--openrouter-embedding-dimensions` |       | `1536`                            | Embedding dimensions (for Qdrant compat)       |

> **Note**: `--vault` (`-v`) is still supported for backwards compatibility but `--path` is preferred.

### Examples

**Basic ingestion (Ollama):**

```bash
./target/release/ingest-vault -p ~/vault -y
```

**Debug a single file:**

```bash
./target/release/ingest-vault -p ~/vault/notes/test.md
```

**Debug with verbose output (shows content/chunk sizes):**

```bash
./target/release/ingest-vault -p ~/vault/notes/test.md --verbose
```

**Preview files (dry run):**

```bash
./target/release/ingest-vault -p ~/vault --dry-run
```

**With OpenRouter for LLM chunking (faster, recommended):**

```bash
./target/release/ingest-vault -p ~/vault \
  --llm-provider openrouter \
  --openrouter-api-key "sk-or-..." \
  -y
```

**With OpenRouter for both LLM and embeddings:**

```bash
./target/release/ingest-vault -p ~/vault \
  --llm-provider openrouter \
  --embedding-provider openrouter \
  --openrouter-api-key "sk-or-..." \
  --qdrant-collection vault \
  -y
```

**With custom retry settings:**

```bash
./target/release/ingest-vault -p ~/vault --retries 3 --retry-delay 2000
```

**With custom chunking model:**

```bash
./target/release/ingest-vault -p ~/vault --chunking-model mistral:7b-instruct-q4_K_M
```

## AI Providers

The tool supports multiple AI providers for LLM chunking and embedding generation.

### Provider Comparison

| Provider   | Type  | Cost        | Speed         | Setup            |
|------------|-------|-------------|---------------|------------------|
| Ollama     | Local | Free        | GPU-dependent | Install + models |
| OpenRouter | Cloud | Pay-per-use | Fast          | API key only     |

### Recommended Configuration

**For speed (OpenRouter LLM + Ollama embeddings):**

```bash
./target/release/ingest-vault -p ~/vault \
  --llm-provider openrouter \
  --openrouter-api-key "sk-or-..." \
  -y
```

This uses:
- OpenRouter for fast LLM-based chunking (cloud)
- Ollama for embeddings (local, free, 1024 dimensions with mxbai-embed-large)

**For fully local (Ollama only):**

```bash
./target/release/ingest-vault -p ~/vault -y
```

### OpenRouter Models

| Model                            | Type      | Cost             | Notes                            |
|----------------------------------|-----------|------------------|----------------------------------|
| `google/gemini-2.0-flash-001`    | LLM       | ~$0.10/1M input  | Default, fast, great for JSON    |
| `deepseek/deepseek-chat`         | LLM       | ~$0.27/1M input  | Good reasoning, cost-effective   |
| `qwen/qwen-2.5-7b-instruct:free` | LLM       | Free             | Free tier, slower                |
| `openai/text-embedding-3-small`  | Embedding | ~$0.02/1M tok    | Default, 1536 dimensions         |

## LLM-Based Chunking

The tool uses an LLM to analyze documents and identify semantic boundaries for chunking. This produces higher-quality chunks compared to fixed-size splitting.

### How It Works

1. The document is sent to the LLM (default: `qwen3:8b` for Ollama)
2. The LLM analyzes the markdown structure and content
3. It identifies natural boundaries (headings, topic changes, code blocks)
4. Chunks are created based on these semantic boundaries
5. If LLM chunking fails, it falls back to fixed-size chunking

### Recommended Ollama Models

| Model                        | VRAM   | Speed          | Quality   | Use Case          |
|------------------------------|--------|----------------|-----------|-------------------|
| `qwen3:8b`                   | ~5GB   | Fast           | Very Good | Default, balanced |
| `llama3.2:3b`                | ~2-3GB | Very Fast      | Good      | Limited VRAM      |
| `llama3.2:1b`                | ~1GB   | Extremely Fast | Decent    | Maximum speed     |
| `mistral:7b-instruct-q4_K_M` | ~4-5GB | Fast           | Very Good | Higher accuracy   |

## Retry Behavior

The tool automatically retries failed requests on network errors using exponential backoff:

| Attempt | Delay | Notes                       |
|---------|-------|-----------------------------|
| 1       | 1s    | Initial retry               |
| 2       | 2s    | Doubled                     |
| 3       | 4s    | Doubled                     |
| 4       | 8s    | Doubled                     |
| 5       | 16s   | Final attempt (default max) |

**Retryable errors** (network issues):

- Connection refused
- Connection timeout
- DNS resolution failure
- Network unreachable

**Non-retryable errors** (will fail immediately):

- HTTP 4xx/5xx responses
- JSON parsing errors
- Request building errors

## Environment Variables

Configuration can also be set via environment variables (or `.env` file):

| Variable                                 | CLI Equivalent                      | Description                          |
|------------------------------------------|-------------------------------------|--------------------------------------|
| `INGEST_VAULT_PATH`                      | `--path`                            | Path to vault or .md file            |
| `INGEST_OLLAMA_URL`                      | `--ollama-url`                      | Ollama API base URL                  |
| `INGEST_OLLAMA_MODEL`                    | `--ollama-model`                    | Ollama embedding model               |
| `INGEST_CHUNKING_MODEL`                  | `--chunking-model`                  | Ollama LLM model for chunking        |
| `INGEST_QDRANT_URL`                      | `--qdrant-url`                      | Qdrant API base URL                  |
| `INGEST_QDRANT_COLLECTION`               | `--qdrant-collection`               | Qdrant collection name               |
| `INGEST_TIMEOUT`                         | `--timeout`                         | Request timeout in seconds           |
| `INGEST_MAX_RETRIES`                     | `--retries`                         | Max retry attempts (default: 5)      |
| `INGEST_RETRY_DELAY`                     | `--retry-delay`                     | Initial retry delay in ms            |
| `INGEST_VERIFY_SSL`                      | `--verify-ssl`                      | Verify SSL certificates (true/false) |
| `INGEST_LLM_PROVIDER`                    | `--llm-provider`                    | AI provider for chunking             |
| `INGEST_EMBEDDING_PROVIDER`              | `--embedding-provider`              | AI provider for embeddings           |
| `INGEST_OPENROUTER_API_KEY`              | `--openrouter-api-key`              | OpenRouter API key                   |
| `INGEST_OPENROUTER_MODEL`                | `--openrouter-model`                | OpenRouter LLM model                 |
| `INGEST_OPENROUTER_EMBEDDING_MODEL`      | `--openrouter-embedding-model`      | OpenRouter embedding model           |
| `INGEST_OPENROUTER_EMBEDDING_DIMENSIONS` | `--openrouter-embedding-dimensions` | Embedding dimensions                 |

**Priority:** CLI arguments > Environment variables > Defaults

### Example .env File (Ollama)

```env
# AI Providers
INGEST_LLM_PROVIDER=ollama
INGEST_EMBEDDING_PROVIDER=ollama

# Ollama
INGEST_OLLAMA_URL=http://localhost:11434
INGEST_OLLAMA_MODEL=mxbai-embed-large

# Qdrant (1024-dim collection for Ollama)
INGEST_QDRANT_URL=https://qdrant.docker.localhost
INGEST_QDRANT_COLLECTION=vault-ollama
```

### Example .env File (OpenRouter)

```env
# AI Providers
INGEST_LLM_PROVIDER=openrouter
INGEST_EMBEDDING_PROVIDER=openrouter
INGEST_OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxx

# Qdrant (1536-dim collection for OpenRouter)
INGEST_QDRANT_URL=https://qdrant.docker.localhost
INGEST_QDRANT_COLLECTION=vault
```

## Project Structure

```txt
script/
├── Cargo.toml              # Project manifest and dependencies
├── README.md               # This file
└── src/
    ├── main.rs             # CLI and sequential processing orchestration
    ├── client.rs           # Ingestion client (chunking, embedding, Qdrant)
    ├── chunking.rs         # Text chunking logic (LLM and fallback)
    ├── config.rs           # Configuration loading and resolution
    ├── qdrant.rs           # Qdrant vector database client
    ├── tags.rs             # Tag extraction from markdown
    ├── types.rs            # Data structures and type definitions
    ├── vault.rs            # Vault scanning and file discovery
    └── ai_providers/       # AI provider abstraction
        ├── mod.rs          # Module exports and provider factory
        ├── traits.rs       # Common trait definitions
        ├── ollama/         # Ollama provider implementation
        │   ├── mod.rs
        │   ├── llm.rs      # LLM-based chunking via Ollama
        │   └── embedding.rs # Embedding generation via Ollama
        └── openrouter/     # OpenRouter provider implementation
            ├── mod.rs
            ├── llm.rs      # LLM-based chunking via OpenRouter
            └── embedding.rs # Embedding generation via OpenRouter
```

### Module Responsibilities

| Module          | Purpose                                                |
|-----------------|--------------------------------------------------------|
| `main.rs`       | CLI parsing, user prompts, sequential processing       |
| `client.rs`     | Orchestrates chunking, embedding, and Qdrant upsert    |
| `chunking.rs`   | LLM-based chunking with fixed-size fallback            |
| `config.rs`     | Load config from CLI, env vars, and defaults           |
| `qdrant.rs`     | Qdrant vector database operations                      |
| `tags.rs`       | Extract tags from YAML frontmatter and inline hashtags |
| `types.rs`      | Data structures: requests, responses, results, config  |
| `vault.rs`      | Recursive file discovery, filtering hidden directories |
| `ai_providers/` | Provider abstraction for Ollama and OpenRouter         |

## Performance

The tool processes files sequentially for stable resource usage with LLM-based chunking:

| Component      | Description                                  |
|----------------|----------------------------------------------|
| Sequential I/O | One file at a time for stable resource usage |
| LLM Chunking   | ~200-500ms per document (Ollama local)       |
|                | ~50-200ms per document (OpenRouter cloud)    |
| Embedding      | ~50-100ms per chunk (Ollama)                 |
| Qdrant Upsert  | ~10-50ms per batch                           |

### Performance Considerations

- Sequential processing is slower but more stable
- OpenRouter LLM chunking is faster than local Ollama
- LLM-based chunking requires GPU resources if using Ollama
- Fallback to fixed-size chunking if LLM fails
- Progress shown as counter (e.g., "1/100", "2/100")

## Output Example

```txt
Scanning directory...
Found 150 markdown files

Proceed with ingesting 150 files? [y/N]: y

Starting ingestion...
  ℹ Using OpenRouter for LLM chunking
  ℹ Using Ollama for embeddings
1/150 notes/rust/ownership.md (0.01 MB) - 3 chunks (245ms)
2/150 notes/rust/lifetimes.md (0.02 MB) - 5 chunks (replaced 5) (312ms)
3/150 notes/web/http.md (0.01 MB) - 2 chunks (189ms)
4/150 ○ notes/empty.md - File is empty
5/150 ✗ notes/broken.md - Connection error (30000ms)
...

════════════════════════════════════════════════════════════
INGESTION COMPLETE
════════════════════════════════════════════════════════════
Files processed: 150
  ✓ Successful:    147
  ✗ Failed:        2
  ○ Skipped:       1

Total chunks:    523
Chunks replaced: 45

Total time:      45.2s
Avg time/file:   301ms
Throughput:      3.3 files/sec
```

### Verbose Output (--verbose)

```txt
Starting ingestion...
(verbose mode: showing debug info)
  ℹ Using Ollama for LLM chunking
  ℹ Using Ollama for embeddings
  ▶ Chunking content (5432 chars) via Ollama...
  ▶ Raw LLM response (truncated to 500 chars):
    {"chunks": ["First chunk...", "Second chunk..."]}
  ▶ Fallback chunking used: no
  ▶ Generated 3 chunks:
    Chunk 0: 1500 chars (~375 tokens)
      Preview: # Introduction to Rust...
    Chunk 1: 1800 chars (~450 tokens)
      Preview: ## Memory Safety...
    Chunk 2: 1200 chars (~300 tokens)
      Preview: ## Conclusion...
  ▶ Generating embeddings for 3 chunks via Ollama...
    Embedding chunk 1/3...
    ✓ Chunk 0 embedded (1024 dimensions)
    ...
  ▶ Generating sparse vectors for 3 chunks...
1/150 notes/rust/ownership.md (0.01 MB) - 3 chunks (245ms) [content: 5432 chars, chunk size: 2000 chars]
```

## Tag Extraction

The tool extracts tags from two sources:

### YAML Frontmatter

```yaml
---
tags:
  - rust
  - programming
---
```

or:

```yaml
---
tags: [rust, programming]
---
```

### Inline Hashtags

```markdown
This note is about #rust and #async programming.
```

### Default Tag

If no tags are found, the default tag `vault` is used.

## Error Handling

| Error Type         | Behavior                                          |
|--------------------|---------------------------------------------------|
| File read error    | Marked as failed, continues to next file          |
| Empty file         | Marked as skipped, continues to next file         |
| LLM chunking error | Falls back to fixed-size chunking, then continues |
| HTTP timeout       | Retried up to max_retries times, then marked fail |
| Connection error   | Retried up to max_retries times, then marked fail |
| Qdrant error       | Marked as failed with error message               |

All errors are collected and reported in the final summary.

## Development

```bash
# Run with cargo (debug mode) - single file
cargo run -- --path ~/vault/test.md

# Run with cargo (debug mode) - directory
cargo run -- --path ~/vault --dry-run

# Run tests
cargo test

# Check formatting
cargo fmt --check

# Run clippy lints
cargo clippy
```
