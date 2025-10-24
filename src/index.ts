#!/usr/bin/env node

/**
 * MCP server that implements RAG functionality for documents in ~/docs directory.
 * Features:
 * - List available documents as resources
 * - Read and query documents using RAG
 * - Add new documents via git clone or wget
 * - Uses Ollama for local embeddings and LLM.
 */

import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  CallToolRequestSchema,
  ListResourcesRequestSchema,
  ListToolsRequestSchema,
  ReadResourceRequestSchema,
  ListPromptsRequestSchema,
  GetPromptRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { exec } from "child_process";
import { promisify } from "util";
import {
  VectorStoreIndex,
  Document,
  storageContextFromDefaults,
  SimpleVectorStore, // Note: SimpleVectorStore might be in core or vectorStores depending on version
  Settings,
} from "llamaindex";
// Import Ollama models
import { Ollama, OllamaEmbedding } from "@llamaindex/ollama"; // *** CHANGED ***

const execAsync = promisify(exec);

// --- Ollama Configuration --- // *** NEW ***
const OLLAMA_BASE_URL = process.env.OLLAMA_BASE_URL || "http://localhost:11434";
const OLLAMA_EMBED_MODEL = process.env.OLLAMA_EMBED_MODEL || "nomic-embed-text";
const OLLAMA_CHAT_MODEL = process.env.OLLAMA_CHAT_MODEL || "llama3.1";
// --- End Ollama Configuration ---

// --- Chunking Configuration ---
const CHUNK_SIZE = parseInt(process.env.CHUNK_SIZE || "1000");
const CHUNK_OVERLAP = parseInt(process.env.CHUNK_OVERLAP || "200");
// --- End Chunking Configuration ---

// Get docs path from environment variable, with fallback
export const DOCS_PATH =
  process.env.DOCS_PATH ||
  path.join(process.env.HOME || process.env.USERPROFILE || "", "docs");

// Ensure docs directory exists
if (!fs.existsSync(DOCS_PATH)) {
  fs.mkdirSync(DOCS_PATH, { recursive: true });
}

// Ensure .indices directory exists
export const INDICES_PATH = path.join(DOCS_PATH, ".indices");
if (!fs.existsSync(INDICES_PATH)) {
  fs.mkdirSync(INDICES_PATH, { recursive: true });
}

// Store indices for each document
const indices: Record<string, { index: VectorStoreIndex; description: string }> =
  {};

/**
 * Normalizes a repository name from its URL or path
 */
export function normalizeRepoName(repoUrl: string): string {
  const parts = repoUrl.split("/");
  return parts[parts.length - 1].replace(".git", "");
}

/**
 * Lists all available documents in the docs directory
 */
export async function listDocuments(): Promise<
  Array<{ id: string; name: string; path: string; description: string }>
> {
  const documents: Array<{
    id: string;
    name: string;
    path: string;
    description: string;
  }> = [];

  const entries = fs.readdirSync(DOCS_PATH, { withFileTypes: true });

  for (const entry of entries) {
    // Skip hidden files/dirs like .indices
    if (entry.name.startsWith(".")) continue;

    const entryPath = path.join(DOCS_PATH, entry.name);
    let description = "";
    let effectivePath = entryPath; // Path used for reading/indexing

    if (entry.isDirectory()) {
        // Check if it's a Git repo
        const gitPath = path.join(entryPath, '.git');
        const isGitRepo = fs.existsSync(gitPath) && fs.statSync(gitPath).isDirectory();
        if (isGitRepo) {
             description = `Git repository: ${entry.name}`;
             // For Git repos, we'll index the directory content
        } else {
             // Check for index.txt within a non-git directory
             const indexPath = path.join(entryPath, 'index.txt');
             const hasIndexFile = fs.existsSync(indexPath) && fs.statSync(indexPath).isFile();
             if(hasIndexFile) {
                 description = `Text document (folder): ${entry.name}`;
                 effectivePath = indexPath; // Index the index.txt file
             } else {
                 // Could be a directory added manually, or a text file dir structure
                 // Treat as a generic directory to index files within
                 description = `Directory (non-repo): ${entry.name}`;
             }
        }
        documents.push({
            id: entry.name,
            name: entry.name,
            path: effectivePath, // Use the effective path for indexing
            description: description,
          });

    } else if (entry.isFile() && entry.name.endsWith(".txt")) {
        // Handle standalone .txt files directly in DOCS_PATH (if desired)
        // This part was missing logic in the original, adding basic handling
        description = `Text file: ${entry.name}`;
        documents.push({
            id: entry.name,
            name: entry.name,
            path: entryPath, // Path to the file itself
            description: description,
        });
    }

  }

  return documents;
}

/**
 * Split large text into chunks with overlap
 */
function splitTextIntoChunks(text: string, chunkSize: number, chunkOverlap: number): string[] {
  if (text.length <= chunkSize) {
    return [text];
  }
  
  const chunks: string[] = [];
  let start = 0;
  
  while (start < text.length) {
    let end = start + chunkSize;
    
    // Try to break at sentence boundary if possible
    if (end < text.length) {
      const lastSentenceEnd = text.lastIndexOf('.', end);
      const lastNewline = text.lastIndexOf('\n', end);
      const breakPoint = Math.max(lastSentenceEnd, lastNewline);
      
      if (breakPoint > start + chunkSize * 0.5) { // Only use break point if it's not too far back
        end = breakPoint + 1;
      }
    }
    
    chunks.push(text.slice(start, end));
    start = end - chunkOverlap;
    
    if (start >= text.length) break;
  }
  
  return chunks;
}

/**
 * Recursively reads files in a directory for indexing.
 * @param dirPath The directory path to read.
 * @returns An array of LlamaIndex Document objects.
 */
export async function readDirectoryRecursively(
  dirPath: string
): Promise<Document[]> {
  const result: Document[] = [];
  const entries = fs.readdirSync(dirPath, { withFileTypes: true });

  for (const entry of entries) {
    const fullPath = path.join(dirPath, entry.name);

    // Skip hidden files/directories and .git directory
    if (entry.name.startsWith(".") || entry.name === ".git") {
      continue;
    }

    if (entry.isDirectory()) {
      const subdirDocs = await readDirectoryRecursively(fullPath);
      result.push(...subdirDocs);
    } else if (entry.isFile()) {
      // Basic check for text-like files, can be expanded
      const isTextFile = /\.(txt|md|js|ts|py|json|yaml|html|css|sh)$/i.test(
        entry.name
      );
      if (isTextFile) {
        try {
          const content = fs.readFileSync(fullPath, "utf-8");
          // Use relative path for metadata if needed, or keep full path
          const relativePath = path.relative(DOCS_PATH, fullPath);
          result.push(
            new Document({
              text: content,
              metadata: {
                name: entry.name,
                source: fullPath, // Keep full path for reference
                path: relativePath, // Relative path might be useful
              },
            })
          );
        } catch (error: any) {
          console.warn(`Failed to read file ${fullPath}: ${error.message}`);
        }
      } else {
         console.warn(`Skipping non-text file: ${fullPath}`);
      }
    }
  }

  return result;
}

/**
 * Load and index a document. Creates index if it doesn't exist.
 * Uses Ollama for embeddings and LLM.
 */
export async function loadDocument(
  documentId: string
): Promise<VectorStoreIndex> {
  if (indices[documentId]?.index) {
    return indices[documentId].index;
  }

  const documentsList = await listDocuments();
  const documentInfo = documentsList.find((c) => c.id === documentId);

  if (!documentInfo) {
    throw new Error(`Document metadata not found for ID: ${documentId}. Ensure it exists in ${DOCS_PATH}.`);
  }

  let llamaDocs: Document[] = [];
  const docStat = fs.statSync(documentInfo.path);

  if (docStat.isDirectory()) {
    console.log(`Indexing directory: ${documentInfo.path}`);
    llamaDocs = await readDirectoryRecursively(documentInfo.path);
    if (llamaDocs.length === 0) {
      console.warn(`No indexable files found in directory: ${documentInfo.path}`);
       // Add a placeholder document to avoid errors with empty indexes
       llamaDocs.push(new Document({
         text: `No indexable content found in document directory '${documentInfo.name}'. Path: ${documentInfo.path}`,
         metadata: { name: 'empty-notice', source: documentInfo.path }
       }));
    }
  } else if (docStat.isFile()) {
    console.log(`Indexing file: ${documentInfo.path}`);
    try {
        const text = fs.readFileSync(documentInfo.path, "utf-8");
        
        // Split large files into chunks
        const textChunks = splitTextIntoChunks(text, CHUNK_SIZE, CHUNK_OVERLAP);
        console.log(`Split file into ${textChunks.length} chunks`);
        
        llamaDocs = textChunks.map((chunk, index) => 
            new Document({
                text: chunk,
                metadata: { 
                    name: documentInfo.id, 
                    source: documentInfo.path,
                    chunkIndex: index,
                    totalChunks: textChunks.length
                },
            })
        );
    } catch(error: any) {
        throw new Error(`Failed to read document file ${documentInfo.path}: ${error.message}`);
    }
  } else {
     throw new Error(`Document path is neither a file nor a directory: ${documentInfo.path}`);
  }


  console.log(`Found ${llamaDocs.length} file(s)/chunk(s) to index for document '${documentId}'.`);


  // --- Use Ollama Embedding --- // *** CHANGED ***
  console.log(`Using Ollama embedding model: ${OLLAMA_EMBED_MODEL} from ${OLLAMA_BASE_URL}`);
  const ollamaEmbed = new OllamaEmbedding({
    model: OLLAMA_EMBED_MODEL,
  });

  // --- Use Ollama LLM --- // *** CHANGED ***
  console.log(`Using Ollama chat model: ${OLLAMA_CHAT_MODEL} from ${OLLAMA_BASE_URL}`);
  const ollamaLLM = new Ollama({
    model: OLLAMA_CHAT_MODEL,
  });

  // Set models globally for LlamaIndex operations
  Settings.embedModel = ollamaEmbed;
  Settings.llm = ollamaLLM as any;
  // --- End Ollama Setup ---

  const persistDir = path.join(INDICES_PATH, documentId);
  console.log(`Using persistence directory: ${persistDir}`);

  // Create storage context
  const storageContext = await storageContextFromDefaults({ persistDir });

  // Create index
  console.log(`Creating or loading index for '${documentId}'...`);
  console.log(`Using chunk size: ${CHUNK_SIZE}, chunk overlap: ${CHUNK_OVERLAP}`);
  
  const index = await VectorStoreIndex.fromDocuments(llamaDocs, {
    storageContext,
  });
  console.log(`Index ready for '${documentId}'.`);

  // Cache index
  indices[documentId] = {
    index,
    description: documentInfo.description,
  };

  return index;
}

/**
 * Clone a git repository to the docs directory
 */
export async function cloneRepository(
  repoUrl: string,
  subdirectory?: string,
  documentName?: string
): Promise<{ name: string; exists: boolean }> {
  const repoName = documentName || normalizeRepoName(repoUrl);
  const repoPath = path.join(DOCS_PATH, repoName);

  if (fs.existsSync(repoPath)) {
     console.log(`Repository directory '${repoName}' already exists. Skipping clone.`);
    return { name: repoName, exists: true };
  } else {
    console.log(`Cloning repository '${repoUrl}' into '${repoName}'...`);
    try {
        if (subdirectory) {
        console.log(`Performing sparse checkout for subdirectory: ${subdirectory}`);
        // Ensure parent directory exists first
        fs.mkdirSync(path.dirname(repoPath), { recursive: true });
        // Create the target directory before initializing git inside it
        fs.mkdirSync(repoPath);

        await execAsync(
            `cd "${repoPath}" && \
            git init && \
            git remote add origin ${repoUrl} && \
            git config core.sparseCheckout true && \
            git config --local core.autocrlf false && \
            echo "${subdirectory}/*" >> .git/info/sparse-checkout && \
            git pull --depth=1 origin main || git pull --depth=1 origin master`
        );
        } else {
        await execAsync(`git clone --depth=1 ${repoUrl} "${repoPath}"`);
        }
        console.log(`Successfully cloned repository '${repoName}'.`);
    } catch (error: any) {
        console.error(`Failed to clone repository ${repoUrl}: ${error.message}`);
        // Attempt to clean up partially created directory if clone failed
        if (fs.existsSync(repoPath)) {
            try {
                fs.rmSync(repoPath, { recursive: true, force: true });
                console.log(`Cleaned up partially created directory: ${repoPath}`);
            } catch (cleanupError: any) {
                console.error(`Error during cleanup of ${repoPath}: ${cleanupError.message}`);
            }
        }
        throw new Error(`Failed to clone repository: ${error.message}`); // Re-throw error after logging
    }

    return { name: repoName, exists: false };
  }
}


/**
 * Download a file from URL to the docs directory, placing it inside a folder named `documentName` as `index.txt`.
 */
export async function downloadFile(
  fileUrl: string,
  documentName: string
): Promise<{ name: string; exists: boolean }> {
  const docDir = path.join(DOCS_PATH, documentName);

  if (fs.existsSync(docDir)) {
    console.log(`Document directory '${documentName}' already exists. Skipping download.`);
    // Check if index.txt exists within, maybe provide more info?
    return { name: documentName, exists: true };
  } else {
    console.log(`Downloading file from '${fileUrl}' into document '${documentName}'...`);
    try {
        fs.mkdirSync(docDir, { recursive: true });
        const filePath = path.join(docDir, "index.txt");
        // Use wget with output redirection, ensure quotes handle special characters
        await execAsync(`wget -O "${filePath}" "${fileUrl}"`);
        console.log(`Successfully downloaded file into '${documentName}/index.txt'.`);
        return { name: documentName, exists: false };
    } catch (error: any) {
        console.error(`Failed to download file ${fileUrl}: ${error.message}`);
         // Attempt cleanup
         if (fs.existsSync(docDir)) {
            try {
                fs.rmSync(docDir, { recursive: true, force: true });
                console.log(`Cleaned up partially created directory: ${docDir}`);
            } catch (cleanupError: any) {
                console.error(`Error during cleanup of ${docDir}: ${cleanupError.message}`);
            }
        }
        throw new Error(`Failed to download file: ${error.message}`); // Re-throw
    }
  }
}


// --- MCP Server Setup --- (No changes needed below this line for Ollama integration)

/**
 * Create MCP server
 */
const server = new Server(
  {
    name: "mcp-docs-rag-ollama", // Updated name
    version: "0.1.1", // Bumped version
  },
  {
    capabilities: {
      resources: {},
      tools: {},
      prompts: {},
    },
  }
);

/**
 * Handler for listing available documents as resources
 */
server.setRequestHandler(ListResourcesRequestSchema, async () => {
  const documents = await listDocuments();

  return {
    resources: documents.map((document) => ({
      uri: `docs:///${document.id}`,
      mimeType: "text/plain", // Keep as plain text for simplicity
      name: document.name,
      description: document.description,
    })),
  };
});

/**
 * Handler for reading a document resource (provides summary or file content)
 */
server.setRequestHandler(ReadResourceRequestSchema, async (request) => {
  const url = new URL(request.params.uri);
  const documentId = url.pathname.replace(/^\//, "");

  const documentsList = await listDocuments();
  const documentInfo = documentsList.find((c) => c.id === documentId);

  if (!documentInfo) {
    throw new Error(`Document metadata not found for resource: ${documentId}`);
  }

  let content: string;
  const docStat = fs.statSync(documentInfo.path);


  if (docStat.isDirectory()) {
     // For directories (like Git repos), list top-level files/dirs as a summary
     try {
        const entries = fs.readdirSync(documentInfo.path, { withFileTypes: true });
        const entryNames = entries
            .filter(e => !e.name.startsWith('.')) // Exclude hidden
            .map(e => e.isDirectory() ? `${e.name}/` : e.name);
        content = `Directory: ${documentInfo.name}\n\nTop-level contents:\n${entryNames.join('\n')}\n\nUse 'rag_query' tool to search within this document.`;
     } catch (error: any) {
         content = `Error reading directory ${documentInfo.path}: ${error.message}`;
     }
  } else if (docStat.isFile()) {
    // For single files (like index.txt), read the content
     try {
        content = fs.readFileSync(documentInfo.path, "utf-8");
     } catch (error: any) {
         content = `Error reading file ${documentInfo.path}: ${error.message}`;
     }
  } else {
     content = `Error: Path ${documentInfo.path} is not a valid file or directory.`;
  }


  return {
    contents: [
      {
        uri: request.params.uri,
        mimeType: "text/plain",
        text: content,
      },
    ],
  };
});

/**
 * Handler for listing available tools
 */
server.setRequestHandler(ListToolsRequestSchema, async () => {
  return {
    tools: [
      {
        name: "list_documents",
        description:
          "List all available documents in the DOCS_PATH directory. Use this tool when users ask: 'What documents are available?', 'Show me what you can search', 'List documents', or when you need to check existing documents before adding new ones. Always use this tool first to check if desired documents already exist before adding new ones.",
        inputSchema: {
          type: "object",
          properties: {},
        },
      },
      {
        name: "rag_query",
        description:
          "Query a document using RAG (Retrieval-Augmented Generation). Use this tool when users ask questions about specific documents, want to search for information, or need to analyze document content. Examples: 'What does the documentation say about X?', 'Search for information about Y', 'Find examples of Z in the code', 'Analyze this document'. Note: If the index does not exist, it will be created automatically when you query, which may take some time the first time.",
        inputSchema: {
          type: "object",
          properties: {
            document_id: {
              type: "string",
              description:
                "ID of the document to query (must match a name from 'list_documents')",
            },
            query: {
              type: "string",
              description: "Query text to run against the document's content",
            },
          },
          required: ["document_id", "query"],
        },
      },
      {
        name: "add_git_repository",
        description:
          "Adds a git repository to the local documents directory with optional sparse checkout of a subdirectory. Use this tool when users want to add GitHub repositories, clone codebases, or add documentation from Git repos. Examples: 'Add this GitHub repo', 'Clone the repository', 'Add the documentation from X repo', 'Include the Y project'. Please do not use 'docs' in the document name.",
        inputSchema: {
          type: "object",
          properties: {
            repository_url: {
              type: "string",
              description: "URL of the git repository to clone (e.g., https://github.com/user/repo.git)",
            },
            document_name: {
              type: "string",
              description:
                "Optional: Custom name for the document folder (defaults to repository name). Use a simple, descriptive name without '-docs' suffix (e.g., 'react' instead of 'react-docs').",
            },
            subdirectory: {
              type: "string",
              description:
                "Optional: Specific subdirectory path within the repo to check out (e.g., 'docs' or 'src/components'). Uses Git's sparse-checkout.",
            },
          },
          required: ["repository_url"],
        },
      },
      {
        name: "add_text_file",
        description:
          "Downloads a text file from a URL and saves it as 'index.txt' inside a specified document folder. Use this tool when users want to add text files, documentation from URLs, or download content from web links. Examples: 'Add this text file', 'Download the documentation from this URL', 'Include this document', 'Add the content from this link'. Please do not use 'docs' in the document name.",
        inputSchema: {
          type: "object",
          properties: {
            file_url: {
              type: "string",
              description: "URL of the text file to download (e.g., https://example.com/file.txt)",
            },
            document_name: {
              type: "string",
              description:
                "Name for the document folder where 'index.txt' will be saved. Choose a descriptive name (e.g., 'hono-docs' instead of 'llms-full.txt')",
            },
          },
          required: ["file_url", "document_name"],
        },
      },
    ],
  };
});

/**
 * Handler for tool calls
 */
server.setRequestHandler(CallToolRequestSchema, async (request) => {
  switch (request.params.name) {
    case "list_documents": {
      const documents = await listDocuments();
      const documentsList = documents
        .map((document) => `- ID: ${document.id} (${document.description})`)
        .join("\n");
      return {
        content: [
          {
            type: "text",
            text: `Available documents in ${DOCS_PATH}:\n\n${documentsList}\n\nTotal documents: ${documents.length}`,
          },
        ],
      };
    }

    case "rag_query": {
      const documentId = String(request.params.arguments?.document_id);
      const query = String(request.params.arguments?.query);

      if (!documentId || !query) {
        throw new Error(
          "document_id and query are required arguments for rag_query"
        );
      }

      try {
        // Ensure document exists conceptually before loading/indexing
        const documentsList = await listDocuments();
        const documentInfo = documentsList.find((c) => c.id === documentId);
        if (!documentInfo) {
            return {
                content: [{
                    type: "text",
                    text: `Document '${documentId}' not found in the list of available documents. Please use list_documents to see available IDs, or add it using add_git_repository/add_text_file.`
                }]
            };
        }

        // Load document (this handles indexing if needed)
        const index = await loadDocument(documentId);

        // --- Use Globally Set Ollama LLM --- // *** SIMPLIFIED ***
        // Settings.llm should already be set by loadDocument
        if (!Settings.llm) {
          // Fallback / Error handling if Settings.llm wasn't set somehow
          console.error("LLM settings not found globally, attempting to set temporarily.");
           Settings.llm = new Ollama({
              model: OLLAMA_CHAT_MODEL,
           }) as any;
        }
        // --- End LLM Handling ---

        const queryEngine = index.asQueryEngine();
        console.log(`Querying document '${documentId}' with: "${query}"`);
        const response = await queryEngine.query({ query });
        console.log("Query successful.");

        return {
          content: [{ type: "text", text: response.toString() }],
        };
      } catch (error: any) {
        console.error(`Error during rag_query for '${documentId}':`, error);
        // Provide more context in the error message back to the client
        return {
          content: [
            {
              type: "text",
              text: `Error processing RAG query for document '${documentId}': ${error.message}. Check server logs for details.`,
            },
          ],
        };
      }
    }

    case "add_git_repository": {
      const repositoryUrl = String(request.params.arguments?.repository_url);
      const subdirectory = request.params.arguments?.subdirectory
        ? String(request.params.arguments?.subdirectory)
        : undefined;
      const documentName = request.params.arguments?.document_name
        ? String(request.params.arguments?.document_name)
        : undefined;

      if (!repositoryUrl) {
        throw new Error("repository_url is a required argument");
      }

      try {
        const result = await cloneRepository(
          repositoryUrl,
          subdirectory,
          documentName
        );

        if (result.exists) {
          return {
            content: [
              {
                type: "text",
                text: `Document folder '${result.name}' already exists. No changes made. Use list_documents to see existing documents.`,
              },
            ],
          };
        } else {
          let responseText = `Successfully added git repository: '${result.name}'`;
          if (subdirectory) responseText += ` (sparse checkout of '${subdirectory}')`;
          return {
            content: [
              {
                type: "text",
                text: `${responseText}. The index will be created automatically on the first query.`,
              },
            ],
          };
        }
      } catch (error: any) {
        console.error("Error adding git repository:", error);
        return {
          content: [
            {
              type: "text",
              text: `Error adding git repository ${repositoryUrl}: ${error.message}. Check server logs.`,
            },
          ],
        };
      }
    }

    case "add_text_file": {
      const fileUrl = String(request.params.arguments?.file_url);
      const documentName = String(request.params.arguments?.document_name);

      if (!fileUrl || !documentName) {
        throw new Error(
          "file_url and document_name are required arguments for add_text_file"
        );
      }

       try {
        const result = await downloadFile(fileUrl, documentName);
        if (result.exists) {
            return {
                content: [{
                    type: "text",
                    text: `Document folder '${result.name}' already exists. No changes made. Use list_documents to see existing documents.`
                }]
            };
        } else {
            return {
                content: [{
                    type: "text",
                    text: `Successfully added document '${result.name}' by downloading content from ${fileUrl} into '${documentName}/index.txt'. The index will be created automatically on the first query.`
                }]
            };
        }
       } catch (error: any) {
            console.error("Error adding text file:", error);
            return {
                content: [{
                    type: "text",
                    text: `Error adding text file from ${fileUrl}: ${error.message}. Check server logs.`
                }]
            };
       }
    }

    default:
      console.error(`Unknown tool called: ${request.params.name}`);
      throw new Error(`Unknown tool: ${request.params.name}`);
  }
});

/**
 * Handler for listing available prompts
 */
server.setRequestHandler(ListPromptsRequestSchema, async () => {
  return {
    prompts: [
      {
        name: "guide_documents_usage",
        description: "Guide on how to use documents and RAG functionality",
      },
    ],
  };
});

/**
 * Handler for getting a prompt
 */
server.setRequestHandler(GetPromptRequestSchema, async (request) => {
  if (request.params.name !== "guide_documents_usage") {
    throw new Error(`Unknown prompt requested: ${request.params.name}`);
  }

  const documents = await listDocuments();
  const documentsList = documents
    .map((doc) => `- ID: ${doc.id} (${doc.description})`)
    .join("\n");

  return {
    messages: [
      {
        role: "user",
        content: {
          type: "text",
          text: "Please list the available documents and guide on how to use the RAG functionality.",
        },
      },
      {
        role: "assistant",
        content: {
          type: "text",
          text: `Here are the documents currently available in ${DOCS_PATH}:\n\n${
            documentsList || "No documents found."
          }\n\nTo ask questions about a specific document, use the 'rag_query' tool with the 'document_id' and your 'query'. For example: @<server_name> rag_query document_id="your_doc_id" query="What is X?"\n\nTo add new documents, use 'add_git_repository' for GitHub repos or 'add_text_file' for single text files from a URL.`,
        },
      },
    ],
  };
});

/**
 * Main function to start the server
 */
async function main() {
  console.log("Starting MCP server with StdioTransport...");
  console.log(`Document Path (DOCS_PATH): ${DOCS_PATH}`);
  console.log(`Indices Path (INDICES_PATH): ${INDICES_PATH}`);
  console.log(`Ollama Endpoint: ${OLLAMA_BASE_URL}`);
  console.log(`Ollama Embedding Model: ${OLLAMA_EMBED_MODEL}`);
  console.log(`Ollama Chat Model: ${OLLAMA_CHAT_MODEL}`);

  const transport = new StdioServerTransport();
  await server.connect(transport);
  console.log("MCP server connected and listening via stdio.");
}

// Start the server
main().catch((error) => {
  console.error("Server encountered fatal error:", error);
  process.exit(1);
});