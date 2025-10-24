# mcp-rag MCP Server

RAG (Retrieval-Augmented Generation) for documents using Ollama

This is a TypeScript-based MCP server that implements a RAG system for documents stored in a local directory. It uses Ollama for local AI processing, allowing users to query documents using local LLMs with context from locally stored repositories and text files.

## Features

### Resources
- List and access documents via `docs://` URIs
- Documents can be Git repositories or text files
- Plain text mime type for content access

### Tools

#### `list_documents`
List all available documents in the DOCS_PATH directory. Use when asking:
- "What documents are available?"
- "Show me what you can search"
- "List documents"

Returns a formatted list of all documents and shows total number of available documents.

#### `rag_query`
Query documents using RAG (Retrieval-Augmented Generation). Use when asking:
- "What does the documentation say about X?"
- "Search for information about Y"
- "Find examples of Z in the code"
- "Analyze this document"

Takes document_id and query as parameters. Returns AI-generated responses with context from documents. Index is created automatically on first query.

#### `add_git_repository`
Clone a Git repository to the docs directory with optional sparse checkout. Use when asking:
- "Add this GitHub repo"
- "Clone the repository"
- "Add the documentation from X repo"
- "Include the Y project"

Parameters:
- `repository_url` (required): URL of the git repository
- `document_name` (optional): Custom name for the document folder
- `subdirectory` (optional): Specific subdirectory path for sparse checkout

#### `add_text_file`
Download a text file from a URL to the docs directory. Use when asking:
- "Add this text file"
- "Download the documentation from this URL"
- "Include this document"
- "Add the content from this link"

Parameters:
- `file_url` (required): URL of the text file to download
- `document_name` (required): Name for the document folder

### Prompts
- `guide_documents_usage` - Guide on how to use documents and RAG functionality
  - Includes list of available documents
  - Provides usage hints for RAG functionality

## Development

Install dependencies:
```bash
npm install
```

Build the server:
```bash
npm run build
```

For development with auto-rebuild:
```bash
npm run watch
```

## Setup

This server requires a local directory for storing documents. By default, it uses `~/docs` but you can configure a different location with the `DOCS_PATH` environment variable.

### Document Structure

The documents directory can contain:
- Git repositories (cloned directories)
- Plain text files (with .txt extension)
- Text files in various formats: `.txt`, `.md`, `.js`, `.ts`, `.py`, `.json`, `.yaml`, `.html`, `.css`, `.sh`

Each document is indexed separately using LlamaIndex with Ollama's local embeddings and language models.

### Prerequisites

This server uses Ollama for local AI processing. You need to have Ollama installed and running:

1. **Install Ollama**: Download from [ollama.ai](https://ollama.ai)
2. **Pull required models**:
   ```bash
   # Pull the embedding model (default: nomic-embed-text)
   ollama pull nomic-embed-text
   
   # Pull the chat model (default: llama3.1)
   ollama pull llama3.1
   ```
3. **Start Ollama server**: The server should be running on `http://localhost:11434`

### Environment Variables

This server uses Ollama for local document indexing and querying. You can configure the following environment variables:

- `DOCS_PATH`: Path to documents directory (default: `~/docs`)
- `OLLAMA_BASE_URL`: Ollama server URL (default: `http://localhost:11434`)
- `OLLAMA_EMBED_MODEL`: Embedding model name (default: `nomic-embed-text`)
- `OLLAMA_CHAT_MODEL`: Chat model name (default: `llama3.1`)
- `CHUNK_SIZE`: Size of text chunks for indexing (default: `1000`)
- `CHUNK_OVERLAP`: Overlap between chunks (default: `200`)

## Installation

To use with Claude Desktop, add the server config:

On MacOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
On Windows: `%APPDATA%/Claude/claude_desktop_config.json`
On Linux: `~/.config/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "docs-rag": {
      "command": "npx",
      "args": ["-y", "@SplicedMind/mcp-rag"],
      "env": {
        "DOCS_PATH": "/Users/username/docs",
        "OLLAMA_BASE_URL": "http://localhost:11434",
        "OLLAMA_EMBED_MODEL": "nomic-embed-text",
        "OLLAMA_CHAT_MODEL": "llama3.1",
        "CHUNK_SIZE": "1000",
        "CHUNK_OVERLAP": "200"
      }
    }
  }
}
```

Make sure to replace `/Users/username/docs` with the actual path to your documents directory.

### Debugging

Since MCP servers communicate over stdio, debugging can be challenging. We recommend using the [MCP Inspector](https://github.com/modelcontextprotocol/inspector), which is available as a package script:

```bash
npm run inspector
```

The Inspector will provide a URL to access debugging tools in your browser.

## Usage

Once configured, you can use the server with Claude to:

1. **Add documents**:
   ```
   Add a new document from GitHub: https://github.com/username/repository
   ```
   or with a custom document name:
   ```
   Add GitHub repository https://github.com/username/repository-name and name it 'framework'
   ```
   or with sparse checkout of a specific directory:
   ```
   Add only the 'src/components' directory from https://github.com/username/repository
   ```
   or combine custom name and sparse checkout:
   ```
   Add the 'examples/demo' directory from https://github.com/username/large-repo and name it 'demo-app'
   ```
   or add a text file:
   ```
   Add this text file: https://example.com/document.txt
   ```

2. **Query documents**:
   ```
   What does the documentation say about X in the Y repository?
   ```

3. **List available documents**:
   ```
   What documents do you have access to?
   ```

The server will automatically handle indexing of documents for efficient retrieval.

## Troubleshooting

### Common Issues

1. **Ollama Connection Error**:
   - Ensure Ollama is running: `ollama serve`
   - Check if the server is accessible: `curl http://localhost:11434`
   - Verify the `OLLAMA_BASE_URL` environment variable

2. **Model Not Found**:
   - Pull the required models: `ollama pull nomic-embed-text` and `ollama pull llama3.1`
   - Check available models: `ollama list`
   - Update environment variables if using different models

3. **Document Indexing Issues**:
   - Check if `DOCS_PATH` directory exists and is writable
   - Ensure documents contain text files (`.txt`, `.md`, `.js`, etc.)
   - Check server logs for specific error messages

4. **MCP Server Connection Issues**:
   - Use the MCP Inspector: `npm run inspector`
   - Verify Claude Desktop configuration file syntax
   - Check that the package is properly installed: `npx @SplicedMind/mcp-rag --help`

### Performance Tips

- **First Query**: The first query on a document will take longer as it creates the index
- **Model Size**: Larger models provide better results but use more resources
- **Document Size**: Very large documents may take time to index initially
- **Memory Usage**: Ollama models require sufficient RAM for optimal performance
