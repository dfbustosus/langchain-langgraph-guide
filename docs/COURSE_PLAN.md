# Doctoral Program: Agentic AI Engineering with LangChain & LangGraph

## Program Overview

**Degree:** PhD in Computer Science (Emphasis: Software Engineering & Artificial Intelligence)
**Duration:** 2 years (4 semesters, 96 weeks)
**Schedule:** Daily sessions, 2 hours each (Monday-Friday)
**Total Contact Hours:** 960 hours (480 sessions)
**Target Audience:** Senior professionals (30+ years experience) in software engineering
**Outcome:** Graduates become the next generation of AI engineers at leading companies, specializing in agentic AI systems, LLM application engineering, and production-grade AI workflows

---

## Program Structure

| Semester | Weeks | Theme | Hours |
|----------|-------|-------|-------|
| 1 | 1-24 | Foundations of LLM Engineering & LangChain | 240h |
| 2 | 25-48 | LangGraph & Agent Architecture | 240h |
| 3 | 49-72 | Advanced Patterns & Production Engineering | 240h |
| 4 | 73-96 | Research Frontiers & Capstone | 240h |

**Each semester:** 6 modules x 4 weeks
**Each module:** 20 sessions (4 weeks x 5 days)
**Each week follows a consistent rhythm:**

| Day | Session Type | Purpose |
|-----|-------------|---------|
| Monday | Theory & Concepts | Foundational lecture, mathematical/architectural foundations |
| Tuesday | Paper Reading & Analysis | Deep dive into seminal and cutting-edge research papers |
| Wednesday | Architecture & Design | System design, patterns, trade-off analysis |
| Thursday | Hands-on Lab | Implementation session with production-quality code |
| Friday | Lab Continuation & Review | Complete lab, peer code review, discussion |

---

## Assessment Framework

| Component | Weight | Description |
|-----------|--------|-------------|
| Weekly Labs | 20% | Production-quality implementations reviewed via PR |
| Module Papers | 15% | Technical analysis papers (2,000-3,000 words each) |
| Paper Presentations | 10% | Critical analysis of assigned research papers |
| Semester Capstone | 20% | End-of-semester integrated project |
| Final Capstone | 25% | 8-week production system with defense |
| Peer Review | 10% | Quality of code reviews and technical feedback |

**Code Standards:** All code must follow SOLID, DRY, KISS, YAGNI principles. Python 3.12+, type-annotated, tested, linted (ruff), formatted (black).

---

# SEMESTER 1: FOUNDATIONS OF LLM ENGINEERING & LANGCHAIN

## Module 1: Transformer Architecture & LLM Internals (Weeks 1-4)

### Week 1: Attention Mechanisms & the Transformer

**Monday - Self-Attention from First Principles**
- The attention function: Q, K, V matrices and scaled dot-product attention
- Multi-head attention: parallel attention heads and concatenation
- Mathematical derivation of attention weights and gradient flow
- Why attention replaced recurrence: O(1) sequential operations vs O(n) for RNNs
- Computational complexity: O(n^2 * d) and its implications

**Tuesday - Paper: "Attention Is All You Need" (Vaswani et al., 2017)**
- Line-by-line analysis of the original Transformer paper
- Positional encoding: sinusoidal functions and why they work
- Encoder-decoder architecture: cross-attention mechanism
- Comparison with contemporary architectures (RNNs, LSTMs, ConvS2S)
- Discussion: What made this paper transformative vs incremental?

**Wednesday - Transformer Variants & Modern Architectures**
- Encoder-only (BERT), decoder-only (GPT), encoder-decoder (T5) architectures
- Key innovations: RoPE (Rotary Position Embeddings), ALiBi, Flash Attention
- KV-cache mechanics and memory-efficient attention
- Grouped Query Attention (GQA) and Multi-Query Attention (MQA)
- Architecture comparison: GPT-4 (speculated), Claude, Gemini, Llama 3

**Thursday - Lab: Implementing Attention from Scratch**
- Implement scaled dot-product attention in pure NumPy
- Build multi-head attention module
- Implement a minimal single-layer Transformer decoder
- Visualize attention patterns on sample text
- Profile memory usage and computational cost

**Friday - Lab Review & Discussion**
- Peer code review of attention implementations
- Performance comparison across implementations
- Discussion: How do modern optimizations (Flash Attention, paged attention) change the game?

**Required Reading:**
- Vaswani et al., "Attention Is All You Need" (2017) - NeurIPS
- Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention" (2022)

---

### Week 2: Pre-training, Alignment & the LLM Training Pipeline

**Monday - The Three-Stage LLM Training Pipeline**
- Stage 1: Pre-training - next-token prediction at scale
- Stage 2: Supervised Fine-Tuning (SFT) - instruction following
- Stage 3: Alignment - RLHF, DPO, and preference optimization
- Data requirements and quality at each stage
- Compute economics: training costs, GPU hours, scaling decisions

**Tuesday - Paper: "Training Language Models to Follow Instructions with Human Feedback" (Ouyang et al., 2022)**
- InstructGPT: the paper that made ChatGPT possible
- RLHF pipeline: SFT -> Reward Model -> PPO optimization
- Key finding: 1.3B InstructGPT outperformed 175B GPT-3 on human preference
- Reward hacking, alignment tax, and failure modes
- Discussion: Is RLHF sufficient for alignment?

**Wednesday - DPO, Constitutional AI & Modern Alignment**
- Direct Preference Optimization: eliminating the reward model
- Mathematical derivation of the DPO objective
- Constitutional AI: principle-based self-critique (Anthropic)
- GRPO (DeepSeek), ORPO, and emerging alignment methods
- Trade-offs: RLHF vs DPO vs Constitutional AI

**Thursday - Lab: Exploring Alignment Through API Behavior**
- Compare aligned vs base model behavior using API calls
- Demonstrate jailbreak patterns and safety boundaries
- Implement a simple Constitutional AI critique loop using LLM API
- Measure behavioral differences across providers (OpenAI, Anthropic, open models)
- Document alignment artifacts and failure modes

**Friday - Lab Review & Alignment Discussion**
- Review findings from alignment exploration lab
- Discussion: What does alignment actually optimize for?
- Implications for agent design and safety

**Required Reading:**
- Ouyang et al., "Training language models to follow instructions with human feedback" (2022) - NeurIPS
- Rafailov et al., "Direct Preference Optimization" (2023) - NeurIPS
- Bai et al., "Constitutional AI: Harmlessness from AI Feedback" (2022)

---

### Week 3: Scaling Laws, Tokenization & Inference

**Monday - Scaling Laws & Emergent Abilities**
- Kaplan et al. scaling laws: power-law relationships (model size, data, compute)
- Chinchilla scaling laws: compute-optimal training
- Emergent abilities: capabilities that appear at scale
- The "bitter lesson" (Rich Sutton) and its implications
- Mixture of Experts (MoE): conditional computation for efficient scaling

**Tuesday - Paper: "Scaling Laws for Neural Language Models" (Kaplan et al., 2020)**
- Power-law relationships between loss and model size/data/compute
- Optimal allocation of compute budget
- Implications for training strategy and model selection
- Comparison with Hoffmann et al. "Training Compute-Optimal LLMs" (Chinchilla)
- Discussion: Where are the limits of scaling?

**Wednesday - Tokenization & Inference Mechanics**
- BPE (Byte Pair Encoding), SentencePiece, tiktoken
- Tokenizer design decisions and their downstream effects
- Autoregressive decoding: greedy, beam search, nucleus sampling, temperature
- Speculative decoding: draft model + verification
- KV-cache, continuous batching, and inference optimization

**Thursday - Lab: Tokenization Analysis & Inference Profiling**
- Compare tokenizers across providers (tiktoken, SentencePiece, HuggingFace)
- Measure token count differences for identical text across models
- Profile inference latency: time-to-first-token vs tokens/second
- Implement temperature and top-p sampling from scratch
- Benchmark cost per token across providers

**Friday - Lab Review & Inference Economics**
- Review tokenization and inference findings
- Discussion: How do tokenization choices affect RAG systems?
- Economic analysis: cost optimization strategies for production

**Required Reading:**
- Kaplan et al., "Scaling Laws for Neural Language Models" (2020)
- Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022)

---

### Week 4: The Modern LLM Landscape & Provider APIs

**Monday - LLM Provider Landscape 2025-2026**
- Closed-source: OpenAI (GPT-4o, o1, o3), Anthropic (Claude 3.5/4), Google (Gemini)
- Open-source: Meta (Llama 3), Mistral, DeepSeek, Qwen
- Reasoning models: o1, o3, DeepSeek-R1 - test-time compute scaling
- Model selection criteria: capability, cost, latency, compliance, data residency
- Multi-model strategies: 75%+ of organizations use multiple models

**Tuesday - Paper: "Language Models are Few-Shot Learners" (Brown et al., 2020)**
- GPT-3 and the emergence of in-context learning
- Few-shot, one-shot, zero-shot capabilities without fine-tuning
- Implications for prompt engineering and application design
- The paradigm shift from fine-tuning to in-context learning
- Discussion: How did this paper change software engineering?

**Wednesday - API Design Patterns & Provider Abstraction**
- OpenAI Chat Completions API architecture
- Anthropic Messages API architecture
- Google Vertex AI / GenAI API patterns
- Cross-provider differences in tool calling, streaming, structured output
- The case for abstraction layers (LangChain, LiteLLM)

**Thursday - Lab: Multi-Provider API Client**
- Build a provider-agnostic LLM client from scratch (no frameworks)
- Implement OpenAI, Anthropic, and Ollama backends
- Add streaming support for all providers
- Implement retry logic with exponential backoff and jitter
- Add token counting and cost tracking

**Friday - Lab Review & Module 1 Synthesis**
- Peer review of multi-provider client implementations
- Discussion: When to use abstraction layers vs direct API calls?
- Module 1 assessment: Technical paper on Transformer architecture trade-offs

**Required Reading:**
- Brown et al., "Language Models are Few-Shot Learners" (2020) - NeurIPS

**Module 1 Deliverable:** Multi-provider LLM client with streaming, retry, and cost tracking. Technical paper (2,000 words) analyzing Transformer architecture trade-offs.

---

## Module 2: LangChain Core Architecture & LCEL (Weeks 5-8)

### Week 5: LangChain Package Architecture & Design Philosophy

**Monday - LangChain Ecosystem Architecture**
- Package structure: langchain-core, langchain, langchain-{provider}, langgraph
- Evolution: v0.1 -> v0.2 -> v0.3 -> v1.0 - what changed and why
- Design philosophy: composability, provider agnosticism, the Runnable protocol
- langchain-core: zero AI-provider dependencies, base abstractions
- LangChain 1.0: create_agent(), middleware system, content blocks

**Tuesday - Source Code Analysis: langchain-core Internals**
- Read and analyze the Runnable interface source code
- BaseLanguageModel, BaseChatModel, BaseRetriever, BaseTool hierarchies
- The Document class and metadata conventions
- How the pipe operator creates RunnableSequence chains
- Discussion: What design patterns does LangChain use? (Strategy, Chain of Responsibility, Observer)

**Wednesday - Provider Integration Architecture**
- How langchain-{provider} packages implement BaseChatModel
- Adapter pattern: wrapping provider SDKs in LangChain abstractions
- init_chat_model() and string shorthand ("openai:gpt-4o")
- Embedding model integration via BaseEmbeddings
- Configuration management: API keys, model parameters, defaults

**Thursday - Lab: Building a LangChain Provider Package**
- Implement a minimal langchain-compatible chat model provider
- Extend BaseChatModel with _generate() and _stream() methods
- Implement tool calling support
- Add proper error handling and retry logic
- Write comprehensive tests

**Friday - Lab Review & Architecture Discussion**
- Peer review of provider implementations
- Discussion: LangChain's abstraction trade-offs - what's gained, what's lost?
- Comparison with alternative approaches (direct SDK, LiteLLM, Instructor)

**Required Reading:**
- LangChain Architecture documentation (official docs)
- LangChain 1.0 announcement blog post

---

### Week 6: The Runnable Protocol & LCEL

**Monday - The Runnable Protocol Deep Dive**
- Runnable interface: invoke, batch, stream, ainvoke, abatch, astream
- RunnableSequence: the pipe operator composition model
- RunnableParallel: concurrent execution and result merging
- RunnableLambda: wrapping arbitrary Python functions
- RunnablePassthrough, RunnableBranch, RunnableWithMessageHistory

**Tuesday - LCEL Internals: How Pipes Compile to Execution Plans**
- How `chain1 | chain2` creates a RunnableSequence
- How `{"key": chain}` creates a RunnableParallel
- Execution flow: input propagation, output mapping, error handling
- Streaming through composed chains: chunk propagation
- astream_events: fine-grained event streaming (v2 format)

**Wednesday - LCEL Patterns for Production**
- Canonical RAG chain pattern
- Branching and routing patterns
- Fallback chains with with_fallbacks()
- Retry patterns with with_retry()
- Dynamic chain construction at runtime

**Thursday - Lab: Building Complex LCEL Chains**
- Build a multi-step chain with parallel execution branches
- Implement a routing chain that selects different processing paths
- Add fallback models and retry logic
- Implement streaming through the entire chain
- Add LangSmith tracing to observe execution flow

**Friday - Lab Review & LCEL Limitations**
- Peer review of LCEL chain implementations
- Discussion: When LCEL is sufficient vs when you need LangGraph
- LCEL in v1.0: still valid for simple chains, not for agents

**Required Reading:**
- LangChain LCEL documentation (official)
- LangChain 1.0 migration guide

---

### Week 7: Chat Models, Messages & Conversation Management

**Monday - Message Types & Conversation Architecture**
- Message taxonomy: SystemMessage, HumanMessage, AIMessage, ToolMessage, FunctionMessage
- Message content: text, image, audio (multi-modal messages)
- content_blocks property (LangChain 1.0): reasoning traces, citations, tool calls
- Conversation history management: windowing, summarization, token budgets
- Cross-provider message translation

**Tuesday - Deep Dive: How Chat Models Process Messages**
- Message serialization to provider-specific formats
- System prompt handling across providers (differences and gotchas)
- Token counting and context window management
- Temperature, top_p, max_tokens, stop sequences - effects on generation
- Structured comparison of provider behaviors

**Wednesday - Conversation Memory Patterns (Pre-LangGraph)**
- ConversationBufferMemory, ConversationSummaryMemory (legacy patterns)
- RunnableWithMessageHistory: the v0.3 approach
- Token budget management: when to summarize vs truncate
- Multi-turn conversation design for agents
- Session management in production

**Thursday - Lab: Conversation Engine with Memory Management**
- Build a conversation engine with configurable memory strategies
- Implement buffer, window, and summary memory variants
- Add token counting with automatic context management
- Support multi-model conversations (switch models mid-conversation)
- Implement conversation persistence (JSON/SQLite)

**Friday - Lab Review & Conversation Design**
- Peer review of conversation engine implementations
- Discussion: Memory management at scale - what breaks?
- Preview: How LangGraph checkpointing replaces manual memory management

**Required Reading:**
- LangChain Chat Model documentation
- Anthropic Messages API specification

---

### Week 8: Output Parsing, Structured Output & Schema Engineering

**Monday - The Structured Output Problem**
- Why unstructured LLM output is insufficient for production systems
- Evolution: regex parsing -> output parsers -> function calling -> native structured output
- LangChain OutputParsers: StrOutputParser, JsonOutputParser, PydanticOutputParser
- Provider-native structured output: OpenAI strict mode, Anthropic structured output
- LangChain 1.0 strategies: ProviderStrategy vs ToolStrategy

**Tuesday - Paper: Structured Output Techniques Survey**
- Prompting-based approaches and their reliability limits
- Function calling as structured output mechanism
- Constrained token sampling: Outlines, Guidance (grammar-based)
- Instructor library: Pydantic-first approach with retries
- Discussion: Which approach for which use case?

**Wednesday - Schema Design for LLM Applications**
- Pydantic v2 model design for LLM output
- Union types, nested models, optional fields - what works with LLMs
- Validation pipelines: parse, validate, retry on failure
- TypedDict vs Pydantic BaseModel vs dataclass - when to use each
- Schema evolution and backward compatibility

**Thursday - Lab: Structured Output Pipeline**
- Implement structured output with ProviderStrategy (OpenAI, Anthropic)
- Implement ToolStrategy fallback for models without native support
- Build a validation pipeline with retry logic on schema violations
- Compare reliability across strategies with a test suite
- Measure latency impact of each approach

**Friday - Lab Review & Module 2 Synthesis**
- Peer review of structured output implementations
- Discussion: The gap between "structured output works" and "structured output is reliable"
- Module 2 assessment: Technical paper on LangChain architectural decisions

**Required Reading:**
- Instructor library documentation
- Pydantic v2 documentation (model design section)

**Module 2 Deliverable:** Provider-agnostic structured output pipeline with validation and retry. Technical paper (2,000 words) analyzing LangChain design decisions and trade-offs.

---

## Module 3: Prompt Engineering & Context Engineering (Weeks 9-12)

### Week 9: Foundational Prompting Techniques

**Monday - Zero-Shot, Few-Shot & Chain-of-Thought Prompting**
- Zero-shot: instruction-only prompting and its limits
- Few-shot: example selection, ordering effects, format sensitivity
- Chain-of-Thought: "Let's think step by step" and explicit reasoning chains
- Mathematical formalization of in-context learning
- When each technique is appropriate (task complexity axis)

**Tuesday - Paper: "Chain-of-Thought Prompting Elicits Reasoning" (Wei et al., 2022)**
- How intermediate reasoning steps improve complex problem solving
- Emergent ability: CoT only works at sufficient model scale
- Ablation studies: what happens when you remove reasoning steps?
- Zero-shot CoT vs few-shot CoT performance comparison
- Discussion: Is the model "reasoning" or pattern-matching?

**Wednesday - Few-Shot Engineering at Scale**
- Dynamic example selection: semantic similarity to query
- Example format: input-output pairs vs narrative vs structured
- Example ordering effects and position bias
- Negative examples and boundary-case examples
- Automated few-shot selection from retrieval systems

**Thursday - Lab: Prompt Engineering Test Harness**
- Build a prompt testing framework with automated evaluation
- Implement zero-shot, few-shot, and CoT variants for 5 task types
- Dynamic example selection using embedding similarity
- Measure accuracy, latency, and cost across strategies
- Statistical significance testing for prompt comparisons

**Friday - Lab Review & Prompting Rigor**
- Peer review of test harness implementations
- Discussion: The 76-percentage-point accuracy swing from formatting alone
- How to establish prompt engineering as an engineering discipline

**Required Reading:**
- Wei et al., "Chain-of-Thought Prompting Elicits Reasoning" (2022) - NeurIPS
- Kojima et al., "Large Language Models are Zero-Shot Reasoners" (2022)

---

### Week 10: Advanced Reasoning Techniques

**Monday - Tree of Thoughts, Self-Consistency & Advanced CoT**
- Tree of Thoughts: multi-path reasoning with LLM-based evaluation
- Self-Consistency: sampling diverse paths and selecting by majority vote
- Chain-of-Thought with Self-Verification
- Step-by-step reasoning with explicit error checking
- Decomposed prompting: breaking complex tasks into sub-problems

**Tuesday - Paper: "Tree of Thoughts" (Yao et al., 2023) + "Self-Consistency" (Wang et al., 2022)**
- ToT: deliberate problem solving through branching and backtracking
- BFS vs DFS search strategies over thought trees
- Self-Consistency: the intuition that complex problems have multiple valid reasoning paths
- Performance comparison: CoT vs Self-Consistency vs ToT
- Discussion: Cost-accuracy trade-off of multi-path reasoning

**Wednesday - Meta-Prompting & Prompt Optimization**
- Meta-prompting: using LLMs to generate and optimize prompts
- Automatic prompt engineering (APE)
- Prompt compression: reducing token count while preserving performance
- Prompt chaining: multi-step prompt sequences for complex tasks
- The limits of prompting: when fine-tuning becomes necessary

**Thursday - Lab: Advanced Reasoning Pipeline**
- Implement Tree of Thoughts with configurable search strategy
- Implement Self-Consistency with majority voting
- Build a prompt chaining system with intermediate validation
- Compare all techniques on a standardized benchmark suite
- Profile token usage and cost per technique

**Friday - Lab Review & Reasoning Limits**
- Peer review of reasoning pipeline implementations
- Discussion: Test-time compute scaling - more inference vs better prompts
- When does complexity hurt more than it helps?

**Required Reading:**
- Yao et al., "Tree of Thoughts: Deliberate Problem Solving with LLMs" (2023) - NeurIPS
- Wang et al., "Self-Consistency Improves Chain of Thought Reasoning" (2023) - ICLR

---

### Week 11: Context Engineering - Dynamic Systems at Scale

**Monday - From Prompt Engineering to Context Engineering**
- Harrison Chase's framework: "building dynamic systems to provide the right information and tools"
- Four components: system instructions, retrieved knowledge, tool results, conversation history
- The shift: static prompts -> dynamic context assembly
- Context engineering as the defining skill of 2025-2026
- Why prompt engineering alone is insufficient for agents

**Tuesday - Dynamic Context Assembly Architecture**
- Runtime context selection based on query analysis
- Tool availability as context: when to include/exclude tools
- Conversation history management: what to keep, summarize, or drop
- Knowledge injection: from vector stores, knowledge graphs, APIs
- Token budget allocation across context components

**Wednesday - Context Window Management**
- Context window sizes across providers (128K, 200K, 1M)
- Long-context performance degradation: the "lost in the middle" phenomenon
- Strategies: hierarchical summarization, sliding window, retrieval-based
- Context caching: Anthropic cache_control, OpenAI cached prompts
- Cost implications of large context windows

**Thursday - Lab: Context Engineering System**
- Build a dynamic context assembly engine
- Implement query analysis for context routing
- Add token budget management with priority-based allocation
- Implement context caching for repeated system prompts
- Measure quality vs context size trade-offs

**Friday - Lab Review & Context Engineering Principles**
- Peer review of context engineering implementations
- Discussion: Andrej Karpathy and Tobi Lutke on context engineering
- The line between context engineering and cognitive architecture

**Required Reading:**
- Harrison Chase, "The Rise of Context Engineering" (LangChain Blog, 2025)
- "Why You Should Outsource Your Agentic Infrastructure But Own Your Cognitive Architecture" (LangChain Blog)

---

### Week 12: Prompt Lifecycle Management & Module Assessment

**Monday - Prompt Versioning, Testing & CI/CD**
- Treating prompts as code artifacts: version control, review, testing
- Prompt registries and template management
- A/B testing infrastructure for prompts
- Regression testing with evaluation datasets
- CI/CD integration: automated quality gates for prompt changes

**Tuesday - Evaluation-Driven Prompt Development**
- Building evaluation datasets for prompt iteration
- Metric selection: accuracy, relevance, coherence, safety
- LLM-as-Judge for prompt comparison
- Statistical rigor: confidence intervals, effect sizes
- The prompt development loop: write, evaluate, iterate

**Wednesday - Production Prompt Architecture**
- Template inheritance and composition patterns
- Environment-specific prompt configuration
- Internationalization and localization of prompts
- Prompt injection defense: detection and mitigation
- Documentation standards for prompt libraries

**Thursday - Lab: Prompt Management System**
- Build a prompt versioning and management system
- Implement template inheritance and composition
- Add automated evaluation on commit (CI integration)
- Build a comparison dashboard for prompt variants
- Implement prompt injection detection

**Friday - Module 3 Capstone Presentations**
- Present prompt management systems
- Peer review and critical analysis
- Module 3 assessment: Technical paper on context engineering architecture

**Module 3 Deliverable:** Prompt management system with versioning, evaluation, and CI/CD. Technical paper (2,500 words) on context engineering architecture for production agents.

---

## Module 4: RAG Systems - Foundations to Production (Weeks 13-16)

### Week 13: Document Loading, Chunking & Text Processing

**Monday - Document Ingestion Architecture**
- The RAG pipeline: Load -> Split -> Embed -> Store -> Retrieve -> Generate
- Document loaders: TextLoader, PyPDFLoader, WebBaseLoader, UnstructuredLoader
- The Document abstraction: page_content + metadata
- Metadata enrichment: source tracking, timestamps, hierarchical structure
- Large-scale ingestion: batching, parallelism, incremental updates

**Tuesday - Chunking Strategies & Their Impact on Retrieval**
- RecursiveCharacterTextSplitter: the default choice and why
- Semantic chunking: splitting by meaning rather than character count
- Hierarchical chunking: parent-child relationships for context preservation
- HTML/Markdown-aware splitting: preserving document structure
- The chunk_size/chunk_overlap trade-off: empirical guidance

**Wednesday - Advanced Text Processing**
- Metadata extraction: automatic entity recognition, topic classification
- Document deduplication strategies
- Multi-format pipeline: PDF, HTML, DOCX, code, tables
- Handling structured data within documents (tables, lists, code blocks)
- Quality assessment of document processing output

**Thursday - Lab: Production Document Processing Pipeline**
- Build a multi-format document ingestion pipeline
- Implement recursive, semantic, and hierarchical chunking
- Add metadata enrichment (source, entities, topic)
- Build incremental update support (detect changes, re-process only deltas)
- Performance benchmark: processing speed, chunk quality metrics

**Friday - Lab Review & Chunking Analysis**
- Compare chunking strategies on retrieval quality
- Discussion: Why chunking is the most underrated part of RAG
- Preview: How chunk quality affects downstream generation

**Required Reading:**
- Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020) - NeurIPS

---

### Week 14: Embeddings, Vector Stores & Similarity Search

**Monday - Embedding Models: Theory & Practice**
- Word embeddings to sentence embeddings: Word2Vec -> BERT -> modern embedding models
- Contrastive learning: how embedding models are trained
- Leading models: OpenAI text-embedding-3, Cohere embed-v3, BGE, E5, Nomic
- Embedding dimensions, normalization, and distance metrics
- Multi-lingual embeddings and cross-lingual retrieval

**Tuesday - Paper: "Dense Passage Retrieval for Open-Domain QA" (Karpukhin et al., 2020)**
- DPR: dense retrieval replacing TF-IDF/BM25 for semantic search
- Dual-encoder architecture: query encoder + passage encoder
- Training with in-batch negatives
- Performance comparison with BM25 and hybrid approaches
- Discussion: When does dense retrieval fail?

**Wednesday - Vector Store Architecture**
- Approximate Nearest Neighbor (ANN) algorithms: HNSW, IVF, ScaNN
- Vector store landscape: Chroma, Pinecone, Qdrant, Milvus, pgvector, Weaviate
- Selection criteria: scale, latency, cost, filtering, hybrid search support
- Indexing strategies and their performance characteristics
- Max Marginal Relevance (MMR) for diversity in results

**Thursday - Lab: Vector Store Comparison Benchmark**
- Set up Chroma (local), pgvector (PostgreSQL), and Qdrant
- Ingest identical document corpus into all three
- Benchmark: indexing speed, query latency, recall@k, memory usage
- Implement MMR search vs standard similarity search
- Test metadata filtering and hybrid search where supported

**Friday - Lab Review & Vector Store Selection**
- Present benchmark results
- Discussion: Vector store selection for different production scenarios
- When to use managed (Pinecone) vs self-hosted (Qdrant) vs embedded (Chroma)

**Required Reading:**
- Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering" (2020)

---

### Week 15: RAG Pipeline Architecture & Retrieval Strategies

**Monday - End-to-End RAG Architecture**
- The canonical LCEL RAG chain pattern
- Query understanding: intent classification, entity extraction
- Retrieval: single-query vs multi-query vs query decomposition
- Generation: context injection, source attribution, hallucination reduction
- Post-processing: answer validation, citation extraction

**Tuesday - Advanced Retrieval Strategies**
- Multi-query retrieval: generate multiple query variants
- Query decomposition: break complex queries into sub-queries
- HyDE (Hypothetical Document Embeddings): generate hypothetical answers, embed them
- Parent-document retrieval: small chunks for precision, large context for generation
- Multi-vector retrieval: summary + chunk + question embeddings per document

**Wednesday - Hybrid Search & Re-ranking**
- BM25 (lexical) + dense vector (semantic) = hybrid search
- Reciprocal Rank Fusion (RRF) for result merging
- Re-ranking: cross-encoders vs ColBERT (late interaction) vs SPLADE
- Performance benchmarks: BM25 alone (62%) vs semantic alone (71%) vs hybrid+rerank (87%)
- When to add re-ranking and the latency trade-off

**Thursday - Lab: Production RAG System**
- Build a complete RAG pipeline with LangChain
- Implement multi-query retrieval with query decomposition
- Add hybrid search (BM25 + vector) with RRF fusion
- Implement cross-encoder re-ranking
- Add source attribution and citation extraction

**Friday - Lab Review & RAG Quality Analysis**
- Evaluate RAG system on a curated test dataset
- Measure: answer accuracy, faithfulness, context relevance
- Discussion: The retrieval quality ceiling - when more retrieval doesn't help

**Required Reading:**
- Gao et al., "Precise Zero-Shot Dense Retrieval without Relevance Labels" (HyDE, 2022)

---

### Week 16: RAG Evaluation & Production Hardening

**Monday - RAG Evaluation Metrics**
- RAGAS framework: Faithfulness, Answer Relevancy, Context Precision, Context Recall
- Component-level evaluation: retrieval quality vs generation quality
- Noise sensitivity: how does irrelevant context affect answers?
- Human evaluation baselines and inter-annotator agreement
- Building evaluation datasets: automatic and manual approaches

**Tuesday - RAG Failure Modes & Debugging**
- Retrieval failures: wrong documents, missing documents, irrelevant context
- Generation failures: hallucination, over-reliance on context, ignoring context
- The "lost in the middle" problem: positional bias in long contexts
- Debugging workflow: trace-based analysis with LangSmith
- Systematic approach to RAG quality improvement

**Wednesday - Production RAG Patterns**
- Caching: semantic caching for repeated queries
- Incremental indexing: handling document updates without full re-index
- Multi-tenant RAG: namespace isolation and access control
- Monitoring: latency tracking, quality metrics, cost per query
- Scaling: horizontal scaling of retrieval, embedding, and generation

**Thursday - Lab: RAG Evaluation Suite**
- Integrate RAGAS evaluation into the Week 15 RAG system
- Build an automated evaluation pipeline with curated test cases
- Implement component-level metrics (retrieval precision/recall + generation quality)
- Add semantic caching and measure cache hit rates
- Create a monitoring dashboard with key metrics

**Friday - Module 4 Capstone Presentations**
- Present production RAG systems with evaluation results
- Peer review and critical analysis
- Module 4 assessment: Technical paper on RAG architecture trade-offs

**Required Reading:**
- RAGAS documentation and paper
- Anthropic's Contextual Retrieval approach (blog post)

**Module 4 Deliverable:** Production-grade RAG system with hybrid search, re-ranking, caching, and comprehensive evaluation suite. Technical paper (2,500 words) on RAG architecture trade-offs for different use cases.

---

## Module 5: Tools, Function Calling & External Integration (Weeks 17-20)

### Week 17: Function Calling & Tool Calling Protocols

**Monday - Tool Calling: The Bridge Between LLMs and External Systems**
- Evolution: prompt-based tool use -> function calling -> native tool calling
- How tool calling works internally: schema definition, model decision, execution loop
- JSON Schema for tool parameter definition
- Cross-provider differences: OpenAI, Anthropic, Google, Mistral
- Parallel tool calling and its implications

**Tuesday - Paper: "Toolformer: Language Models Can Teach Themselves to Use Tools" (Schick et al., 2023)**
- Self-supervised tool learning without explicit function calling
- How models learn when and which tools to invoke
- API call annotation and filtering pipeline
- Implications for agent tool use design
- Discussion: Self-taught vs explicitly-defined tool use

**Wednesday - LangChain Tool Architecture**
- The @tool decorator and BaseTool class
- args_schema: Pydantic models for parameter validation
- Tool binding: llm.bind_tools() and the ToolMessage response
- Error handling in tool execution
- Tool result formatting for LLM consumption

**Thursday - Lab: Custom Tool Suite**
- Build 5 production-quality tools: web search, calculator, database query, file I/O, API client
- Implement comprehensive argument validation with Pydantic
- Add error handling with structured error responses
- Build a tool registry with dynamic tool selection
- Test tool calling across OpenAI and Anthropic models

**Friday - Lab Review & Tool Design Patterns**
- Peer review of tool implementations
- Discussion: Tool description engineering - how description quality affects selection
- Common pitfalls: over-complex tools, poor descriptions, missing error handling

**Required Reading:**
- Schick et al., "Toolformer: Language Models Can Teach Themselves to Use Tools" (2023)

---

### Week 18: Advanced Tool Patterns & Orchestration

**Monday - Tool Orchestration Patterns**
- Sequential tool chains: output of one tool feeds the next
- Parallel tool execution: independent tools called concurrently
- Conditional tool use: model decides which tools to invoke
- Tool result injection: formatting results for optimal LLM consumption
- Tool call limits and recursion management

**Tuesday - Building Complex Tools: Database, API & File System**
- SQL tools with query validation and injection prevention
- REST API tools with authentication and rate limiting
- File system tools with sandboxing and access control
- Web scraping tools with content extraction
- Code execution tools with sandboxed environments

**Wednesday - Tool Testing & Reliability**
- Unit testing tools in isolation
- Integration testing with real LLM tool selection
- Mocking strategies for external service tools
- Measuring tool reliability: selection accuracy, execution success rate
- Tool performance monitoring in production

**Thursday - Lab: Tool-Augmented Research Agent**
- Build an agent that uses tools to research a topic
- Implement: web search, content extraction, summarization, citation tools
- Add tool result caching to avoid redundant calls
- Implement tool call budgets (max tool calls per query)
- Measure research quality vs tool call count

**Friday - Lab Review & Tool Architecture Discussion**
- Present research agent capabilities and limitations
- Discussion: How many tools is too many? Tool selection degradation at scale
- Anthropic's approach: Tool Search Tool for dynamic discovery

**Required Reading:**
- Qin et al., "ToolLLM: Facilitating LLMs to Master 16000+ Real-world APIs" (2023)

---

### Week 19: Model Context Protocol (MCP) - Architecture & Implementation

**Monday - MCP: The Universal Tool Integration Standard**
- Origin: Anthropic, November 2024; now under Linux Foundation (AAIF)
- The problem MCP solves: N models x M tools = N*M integrations -> N+M
- Architecture: MCP Servers, MCP Clients, JSON-RPC 2.0 transport
- Three primitives: Tools, Resources, Prompts
- Transport: stdio (local) and Streamable HTTP (remote)

**Tuesday - MCP Protocol Deep Dive**
- JSON-RPC 2.0 message format
- Server capability discovery and negotiation
- Tool schema definition and invocation flow
- Resource access: URIs, MIME types, subscriptions
- Security: OAuth 2.0 Resource Servers, RFC 8707 Resource Indicators

**Wednesday - MCP Ecosystem & Integration Landscape**
- 5,800+ MCP servers, 300+ clients
- Adoption: Cursor, Claude Desktop, VS Code, OpenAI, Google, Microsoft
- Building MCP servers: Python SDK and TypeScript SDK
- Server registries and discovery mechanisms
- Governance: Agentic AI Foundation (AAIF)

**Thursday - Lab: Building an MCP Server**
- Build a custom MCP server exposing 3+ tools
- Implement resource access for data sources
- Add prompt templates as reusable prompts
- Test with Claude Desktop and/or Cursor as MCP clients
- Implement proper error handling and logging

**Friday - Lab Review & MCP Future**
- Present MCP server implementations
- Discussion: MCP vs direct tool calling - when to use each
- Preview: MCP + A2A as the infrastructure layer for agent ecosystems

**Required Reading:**
- MCP Specification (modelcontextprotocol.io)
- Anthropic, "Introducing the Model Context Protocol" (2024)

---

### Week 20: API Integration Patterns & Module Assessment

**Monday - External Service Integration Architecture**
- Authentication patterns: API keys, OAuth 2.0, service accounts
- Rate limiting and quota management across multiple services
- Retry strategies: exponential backoff, circuit breaker, bulkhead
- Response caching: TTL-based, semantic, and invalidation strategies
- Error propagation: how external failures affect agent behavior

**Tuesday - Webhook, Event-Driven & Asynchronous Integrations**
- Webhook-driven tool updates
- Event-driven architectures for agent notifications
- Long-running tool calls: polling vs callback patterns
- Timeout management for external service calls
- Idempotency in tool execution

**Wednesday - Integration Testing & Observability**
- Contract testing for external service integrations
- Mock servers for development and testing
- Distributed tracing across agent + external services
- Alert design: what to monitor in tool integrations
- Cost attribution for external API calls

**Thursday - Lab: Integration Platform**
- Build a tool integration platform with 5+ external services
- Implement authentication management (key rotation, OAuth refresh)
- Add circuit breaker pattern for fault tolerance
- Build comprehensive integration tests with mock servers
- Create observability dashboard for integration health

**Friday - Module 5 Capstone Presentations**
- Present integration platforms
- Module 5 assessment: Technical paper on tool integration architecture

**Module 5 Deliverable:** MCP server + integration platform with authentication, fault tolerance, and observability. Technical paper (2,500 words) on MCP and tool integration patterns for production agents.

---

## Module 6: Observability, Testing & Evaluation (Weeks 21-24)

### Week 21: LangSmith - Tracing & Observability

**Monday - Observability as a Non-Negotiable**
- 89% of production teams implement agent observability (industry data)
- The tree-of-runs model: root runs, child runs, nested spans
- What to trace: LLM calls, tool invocations, retrieval steps, custom events
- Token usage and latency tracking per step
- Multi-framework tracing: LangSmith is framework-agnostic

**Tuesday - LangSmith Deep Dive**
- SDK setup: LANGSMITH_TRACING, LANGSMITH_API_KEY
- Automatic tracing with LangChain/LangGraph
- Manual tracing with @traceable decorator and RunTree
- Annotations, feedback, and notes on traces
- Dashboard: filtering, searching, grouping traces

**Wednesday - Production Observability Architecture**
- Sampling strategies for high-traffic applications
- Cost-aware tracing: what to trace, what to skip
- Alerting on latency, error rate, and quality metrics
- Correlation between tracing data and business metrics
- Alternatives: Weights & Biases, Arize Phoenix, Helicone, LangWatch

**Thursday - Lab: Comprehensive Tracing Setup**
- Instrument a complete application with LangSmith tracing
- Add custom metadata and tags to runs
- Implement latency and cost tracking dashboards
- Build automated alerts for error rate spikes
- Compare trace data across different model configurations

**Friday - Lab Review & Observability Strategy**
- Present tracing implementations
- Discussion: Observability vs privacy - what to trace in regulated industries
- The cost of comprehensive tracing at scale

**Required Reading:**
- LangSmith documentation (observability section)
- State of Agent Engineering Survey (observability findings)

---

### Week 22: Evaluation Frameworks - LLM-as-Judge, RAGAS, DeepEval

**Monday - The Evaluation Problem**
- Why evaluating LLM applications is fundamentally different from traditional software testing
- Human evaluation: the gold standard and its scalability limits
- Heuristic evaluation: regex, keyword matching, code compilation
- LLM-as-Judge: using models to evaluate models
- The evaluation taxonomy: offline, online, human, automated

**Tuesday - Paper: "Judging LLM-as-a-Judge" (Zheng et al., 2023)**
- MT-Bench and Chatbot Arena methodology
- LLM-as-Judge agreement with humans: up to 85% (higher than human-to-human 81%)
- Position bias, verbosity bias, self-enhancement bias
- Pairwise comparison vs pointwise scoring
- Discussion: Can we trust AI to judge AI?

**Wednesday - RAGAS, DeepEval & Evaluation Tooling**
- RAGAS: Faithfulness, Answer Relevancy, Context Precision, Context Recall
- DeepEval: 14+ metrics, "Pytest for LLM apps"
- G-Eval: chain-of-thought evaluation with custom criteria
- Custom evaluator design: domain-specific quality metrics
- Evaluation dataset management and curation

**Thursday - Lab: Multi-Framework Evaluation Pipeline**
- Implement RAGAS evaluation on the Module 4 RAG system
- Add DeepEval metrics: hallucination, bias, toxicity
- Build a custom LLM-as-Judge evaluator for domain-specific quality
- Create an evaluation comparison dashboard
- Automate evaluation as part of the development workflow

**Friday - Lab Review & Evaluation Rigor**
- Compare results across evaluation frameworks
- Discussion: When evaluators disagree - meta-evaluation strategies
- The evaluation treadmill: improving evaluation improves the system

**Required Reading:**
- Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023)
- RAGAS documentation

---

### Week 23: Testing Strategies for LLM Applications

**Monday - The Testing Pyramid for LLM Applications**
- Unit tests: individual tools, parsers, formatters (deterministic)
- Integration tests: chains with mocked LLM responses
- Evaluation tests: LLM output quality on curated datasets
- Regression tests: automated quality gates in CI/CD
- End-to-end tests: full system behavior validation

**Tuesday - Deterministic vs Non-Deterministic Testing**
- Strategies for testing non-deterministic LLM output
- Assertion design: semantic assertions, structural assertions, constraint assertions
- Temperature 0 testing: reducing but not eliminating non-determinism
- Statistical testing: running N iterations and measuring consistency
- Snapshot testing for LLM applications

**Wednesday - CI/CD Integration for LLM Applications**
- LangSmith + pytest integration
- Evaluation datasets as test fixtures
- Quality thresholds as CI gates (accuracy > 0.85, faithfulness > 0.9)
- Prompt regression testing: detect quality degradation from prompt changes
- Cost budgets: maximum spending per test suite run

**Thursday - Lab: Complete Test Suite**
- Build a comprehensive test suite for the semester's applications
- Implement unit, integration, and evaluation test layers
- Add CI/CD configuration (GitHub Actions) with quality gates
- Implement cost-bounded test runs
- Create a test quality dashboard

**Friday - Lab Review & Testing Philosophy**
- Present test suites and CI/CD configurations
- Discussion: How much testing is enough for LLM applications?
- The cost-quality trade-off in evaluation-heavy test suites

**Required Reading:**
- LangSmith evaluation documentation
- DeepEval documentation

---

### Week 24: Semester 1 Capstone - End-to-End RAG System

**Monday - Capstone Requirements & Architecture Planning**
- Build a production-grade RAG system from scratch
- Requirements: multi-format document ingestion, hybrid search, re-ranking, structured output, evaluation, observability, CI/CD
- Architecture design session: component diagram, data flow, deployment plan
- Team formation (if applicable) and work allocation

**Tuesday - Capstone Implementation Day 1**
- Document processing pipeline with multi-format support
- Vector store setup with hybrid search
- Core RAG chain implementation

**Wednesday - Capstone Implementation Day 2**
- Structured output with schema validation
- Conversation history management
- Observability instrumentation with LangSmith

**Thursday - Capstone Implementation Day 3**
- Evaluation suite with RAGAS and custom metrics
- CI/CD pipeline with quality gates
- Performance optimization and load testing

**Friday - Semester 1 Capstone Presentations**
- 20-minute presentation per team/individual
- Live demo with Q&A
- Peer evaluation and feedback
- Semester 1 assessment finalization

**Semester 1 Capstone Deliverable:** Production-grade RAG system with full pipeline (ingestion, hybrid search, re-ranking, structured output, evaluation, observability, CI/CD, documentation). Working code repository with comprehensive tests.

---

# SEMESTER 2: LANGGRAPH & AGENT ARCHITECTURE

## Module 7: LangGraph Fundamentals (Weeks 25-28)

### Week 25: Graph Theory for Agent Orchestration & StateGraph

**Monday - Why Graphs? The Case for Stateful Agent Orchestration**
- Limitations of linear chains for complex workflows
- LangGraph design philosophy: inspired by Google's Pregel and Apache Beam
- Directed graphs as a natural model for agent workflows
- Comparison with alternatives: DAGs, state machines, finite automata
- When to use LangGraph vs LCEL vs raw Python

**Tuesday - StateGraph: The Foundation**
- StateGraph class and its API
- State definition with TypedDict
- State reducers: default overwrite, add (accumulate), add_messages (smart message handling)
- Annotated types for reducer specification
- MessagesState: the prebuilt convenience state

**Wednesday - State Design Principles**
- Keep state minimal, explicit, and typed
- Input schemas and output schemas for data restriction
- Context schemas for runtime configuration
- State key naming conventions and evolution strategies
- Anti-patterns: over-broad state, untyped state, mutable state references

**Thursday - Lab: First LangGraph Application**
- Build a simple chatbot as a StateGraph
- Implement custom state with typed reducers
- Add tool calling with a tool node
- Implement conditional routing based on tool calls vs final answer
- Visualize the graph with get_graph().draw_mermaid()

**Friday - Lab Review & Graph Design**
- Peer review of graph implementations
- Discussion: State design trade-offs
- Comparison: the same application as LCEL chain vs LangGraph

**Required Reading:**
- LangGraph official documentation (graph API section)
- LangGraph conceptual guide

---

### Week 26: Nodes, Edges, Conditional Routing & Compilation

**Monday - Nodes: The Compute Units of a Graph**
- Node functions: (state, config, runtime) -> state_update
- The config parameter: thread_id, tracing metadata, recursion limits
- Return semantics: partial state updates (only changed keys)
- Special nodes: START and END
- Node naming conventions and their impact on tracing

**Tuesday - Edges: Connecting the Graph**
- Unconditional edges: deterministic transitions
- Conditional edges: function-based routing
- Conditional entry edges from START
- Path map: explicit mapping of return values to node names
- Edge design: clarity of control flow vs flexibility

**Wednesday - Compilation: From Graph Definition to Executable**
- graph.compile() and what it does
- Checkpointer attachment at compilation time
- Cache configuration with CachePolicy
- Recursion limits and RemainingSteps for graceful degradation
- The compiled graph as a Runnable: invoke, stream, batch

**Thursday - Lab: Complex Routing Graph**
- Build a multi-path workflow with conditional routing
- Implement at least 5 nodes with different responsibilities
- Add conditional edges with multiple routing paths
- Use RemainingSteps for graceful degradation near recursion limits
- Visualize and verify the routing logic

**Friday - Lab Review & Routing Patterns**
- Present routing graph implementations
- Discussion: Routing complexity management
- When conditional edges become hard to maintain

**Required Reading:**
- LangGraph documentation: nodes, edges, compilation

---

### Week 27: Advanced Routing - Send, Command & Map-Reduce

**Monday - Send: Map-Reduce Patterns in LangGraph**
- The Send primitive: dynamically creating parallel node invocations
- Map-reduce workflow: split work, process in parallel, aggregate results
- Fan-out: generating Send objects from conditional edge functions
- Fan-in: state reducers collecting parallel results
- Use cases: parallel document processing, multi-source retrieval, batch analysis

**Tuesday - Command: Combined State Update + Navigation**
- The Command primitive: update state and specify next node in one return
- Command vs traditional edges: when to use each
- Command with goto, update, and resume
- Command for inter-node communication patterns
- Subgraph navigation with Command

**Wednesday - Subgraphs: Composing Graphs Within Graphs**
- Why subgraphs: modularity, encapsulation, independent state
- State mapping between parent and child graphs
- Streaming from subgraphs: the subgraphs=True parameter
- Namespace tuples for identifying subgraph events
- Subgraph vs node: when to extract into a subgraph

**Thursday - Lab: Map-Reduce Research Pipeline**
- Build a research pipeline using Send for parallel processing
- Implement: query decomposition -> parallel research per sub-query -> aggregation
- Use Command for state management within the pipeline
- Extract a reusable subgraph for the research step
- Measure parallelism benefits vs sequential execution

**Friday - Lab Review & Composition Patterns**
- Present research pipeline implementations
- Discussion: Graph composition as a scaling strategy
- Complex graph readability and maintainability

**Required Reading:**
- LangGraph documentation: Send, Command, subgraphs

---

### Week 28: Execution Model, Metadata & Graph Introspection

**Monday - LangGraph Execution Model**
- Step-by-step execution semantics
- Parallel node execution within a single step
- State snapshot semantics: consistent reads within a step
- Metadata access: langgraph_step, langgraph_node, langgraph_triggers
- Execution ordering guarantees

**Tuesday - Graph Introspection & Debugging**
- get_graph(): graph structure inspection
- Mermaid diagram generation for visualization
- State inspection at any step via checkpointing
- Trace analysis with LangSmith integration
- Common debugging patterns: state inspection, edge tracing, node profiling

**Wednesday - Graph Migrations & State Schema Evolution**
- Adding/removing nodes in running systems
- State key additions and removals: backward/forward compatibility
- Interrupted threads: constraints on topology changes
- Migration strategies for production deployments
- Version management for graph definitions

**Thursday - Lab: Observable Graph with Introspection**
- Build a complex graph with comprehensive introspection
- Add custom metadata to every node execution
- Implement a debug mode with state logging at each step
- Build a visualization tool that renders graph execution traces
- Test graph migration: add/remove nodes on existing threads

**Friday - Module 7 Capstone & Review**
- Present graph implementations with introspection capabilities
- Module 7 assessment: Technical paper on LangGraph architecture vs alternative orchestration approaches

**Module 7 Deliverable:** Complex multi-path graph with Send/Command, subgraphs, introspection, and migration support. Technical paper (2,500 words) comparing LangGraph architecture with alternatives (Temporal, Prefect, direct orchestration).

---

## Module 8: Agent Design Patterns (Weeks 29-32)

### Week 29: ReAct Pattern - Theory & Implementation

**Monday - ReAct: The Dominant Agent Pattern**
- Reasoning + Acting: the thought-action-observation loop
- Mathematical formalization: augmented action space with thoughts
- Why interleaved reasoning improves tool use accuracy
- ReAct as the default pattern in LangChain 1.0 (create_agent)
- Limitations: context window growth, reasoning drift, tool selection errors

**Tuesday - Paper: "ReAct: Synergizing Reasoning and Acting" (Yao et al., 2022)**
- Comparison with chain-of-thought (reasoning only) and action-only approaches
- Performance on HotpotQA, FEVER, ALFWorld, WebShop benchmarks
- Error analysis: reasoning errors vs action errors vs observation errors
- The synergy hypothesis: reasoning improves actions, actions improve reasoning
- Discussion: ReAct in practice - does it match the paper's findings?

**Wednesday - ReAct Implementation Architecture**
- The LangChain 1.0 create_agent() default loop
- Tool selection: how models decide which tool to use
- Observation formatting: how tool results are presented back to the model
- Stopping conditions: final answer detection, max iterations, timeout
- Error recovery: tool execution failures, invalid tool calls

**Thursday - Lab: ReAct Agent from Scratch**
- Implement a ReAct agent using LangGraph (not using prebuilt)
- Build the reasoning-action-observation loop explicitly as a graph
- Implement proper stopping conditions and error recovery
- Add detailed tracing to observe reasoning quality
- Benchmark against the prebuilt create_agent

**Friday - Lab Review & ReAct Analysis**
- Compare hand-built vs prebuilt ReAct agents
- Discussion: When does ReAct fail? Tool selection accuracy at scale
- The context window problem: how conversation history grows

**Required Reading:**
- Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (2022) - ICLR 2023

---

### Week 30: Plan-and-Execute Pattern

**Monday - Plan-and-Execute: Separating Thinking from Doing**
- Architecture: Planner LLM generates plan -> Executor carries out steps
- Explicit vs implicit planning: why explicit plans improve complex task completion
- Replanning: revising the plan based on intermediate results
- DAG-based planning: modeling step dependencies for parallel execution
- Comparison with ReAct: when to use each

**Tuesday - Plan-and-Execute Variants**
- Basic Plan-and-Execute: plan once, execute sequentially
- Replanning: plan, execute step, evaluate, replan if needed
- Hierarchical planning: high-level plan decomposed into sub-plans
- Constraint-aware planning: respecting resource limits and dependencies
- Plan verification: self-checking the plan before execution

**Wednesday - Implementation Architecture in LangGraph**
- Graph structure: planner node -> executor subgraph -> evaluator node -> replan or finish
- State design: plan representation, execution progress, intermediate results
- The planner prompt: how to instruct models to generate executable plans
- Executor design: mapping plan steps to tool invocations
- Plan adaptation: handling step failures without full replanning

**Thursday - Lab: Plan-and-Execute Research Agent**
- Build a plan-and-execute agent that researches and writes reports
- Implement: planner, executor, evaluator, replanner nodes
- Support plan modification based on intermediate findings
- Add plan visualization showing progress and status
- Compare output quality with a ReAct agent on the same tasks

**Friday - Lab Review & Pattern Comparison**
- Present plan-and-execute vs ReAct comparison results
- Discussion: Task complexity threshold where planning becomes necessary
- Cost analysis: planning overhead vs quality improvement

**Required Reading:**
- Wang et al., "Plan-and-Solve Prompting" (2023)

---

### Week 31: Reflection & Self-Critique Patterns

**Monday - Reflection: Agents That Improve Their Own Output**
- The reflection loop: generate -> critique -> revise -> evaluate
- Reflexion (Shinn et al.): verbal reinforcement learning with episodic memory
- Self-Refine (Madaan et al.): iterative refinement with self-feedback
- Inner vs outer reflection: within a single response vs across attempts
- When reflection helps vs when it's wasted computation

**Tuesday - Paper: "Reflexion: Language Agents with Verbal Reinforcement Learning" (Shinn et al., 2023)**
- Verbal reinforcement: natural language reflection instead of scalar rewards
- Episodic memory: storing and retrieving past reflections
- Performance improvements: HumanEval 80% -> 91% with reflection
- The reflection prompt: how to instruct models to self-critique
- Discussion: Does reflection truly improve or just add noise?

**Wednesday - Implementing Reflection in LangGraph**
- Graph structure: generator node -> critic node -> decision node (revise or accept)
- Quality criteria design: what makes a "good enough" output
- Critic prompt engineering: specific, actionable feedback
- Iteration limits: preventing infinite reflection loops
- Combining reflection with other patterns (Reflective ReAct, Reflective Plan-and-Execute)

**Thursday - Lab: Self-Improving Code Generator**
- Build a code generation agent with reflection
- Implement: generator, critic (with specific criteria), reviser
- Add code execution for automated testing of generated code
- Implement episodic memory: store past reflections for similar tasks
- Measure improvement per reflection iteration

**Friday - Lab Review & Reflection Effectiveness**
- Analyze reflection effectiveness across different task types
- Discussion: Diminishing returns in reflection iterations
- The cost of reflection: tokens, latency, and when it's not worth it

**Required Reading:**
- Shinn et al., "Reflexion: Language Agents with Verbal Reinforcement Learning" (2023)
- Madaan et al., "Self-Refine: Iterative Refinement with Self-Feedback" (2023)

---

### Week 32: Pattern Composition & Selection Framework

**Monday - Composing Patterns: ReAct + Reflection, Plan-and-Execute + Reflection**
- Pattern composition as a design strategy
- ReAct with inner reflection: think-critique-act
- Plan-and-Execute with reflection: plan-execute-reflect-replan
- Multi-pattern agents: selecting patterns based on task characteristics
- Cognitive architecture design: Harrison Chase's framework

**Tuesday - Pattern Selection Framework**
- Task complexity analysis: simple queries, multi-step tasks, creative generation
- Decision tree for pattern selection
- Resource constraints: latency budget, cost budget, quality requirements
- Hybrid approaches: start with ReAct, escalate to Plan-and-Execute
- Industry data: which patterns are used in production (survey insights)

**Wednesday - Cognitive Architecture Design**
- "Outsource infrastructure, own cognitive architecture" - Harrison Chase
- What makes a cognitive architecture: the arrangement of LLM calls, tools, and state
- Domain-specific cognitive architectures vs general-purpose agents
- The design space: autonomy level, tool access, memory depth, planning horizon
- Case studies: customer support, code generation, research, data analysis

**Thursday - Lab: Adaptive Pattern Agent**
- Build an agent that dynamically selects its execution pattern
- Implement task complexity analysis as the first step
- Route to ReAct (simple), Plan-and-Execute (complex), or Reflection (creative)
- Add pattern transition: escalate from ReAct to planning mid-task
- Benchmark: measure task completion rate vs fixed-pattern agents

**Friday - Module 8 Capstone & Review**
- Present adaptive pattern agents with benchmark results
- Module 8 assessment: Technical paper on cognitive architecture design

**Module 8 Deliverable:** Adaptive multi-pattern agent that dynamically selects execution strategy. Technical paper (2,500 words) on cognitive architecture design principles and pattern selection trade-offs.

---

## Module 9: Persistence, Human-in-the-Loop & Recovery (Weeks 33-36)

### Week 33: Checkpointing Architecture & Persistence Backends

**Monday - Why Persistence Changes Everything**
- Stateless vs stateful agents: the production requirement
- Checkpointing: saving state after every node execution
- What checkpointing enables: conversation memory, HITL, time travel, crash recovery
- Checkpoint anatomy: state snapshot, metadata, parent checkpoint
- Thread model: each conversation gets a unique thread_id

**Tuesday - Persistence Backends: Development to Production**
- MemorySaver: in-memory, development only, data lost on restart
- SqliteSaver: local disk, good for development and single-server
- PostgresSaver: production-grade, multi-server, durable
- Connection pooling with PostgresSaver: asyncpg vs psycopg pool
- Custom checkpointers: implementing the BaseCheckpointSaver interface

**Wednesday - State Persistence Patterns**
- Thread-based state: per-conversation persistence
- Cross-thread state: the Store interface for long-term memory
- InMemoryStore vs database-backed stores
- State serialization and deserialization
- State migration: handling schema changes in persisted state

**Thursday - Lab: Production Persistence Layer**
- Implement a LangGraph agent with PostgresSaver
- Set up connection pooling with proper pool sizing
- Implement conversation resume: stop and restart mid-conversation
- Test crash recovery: kill process mid-execution and resume
- Measure persistence overhead: latency impact of checkpointing

**Friday - Lab Review & Persistence Architecture**
- Present persistence implementations
- Discussion: Checkpointing at scale - storage growth and cleanup strategies
- When checkpointing is too expensive

**Required Reading:**
- LangGraph documentation: persistence and checkpointing

---

### Week 34: Human-in-the-Loop - Interrupts, Approval & Command

**Monday - Human-in-the-Loop: Why Full Autonomy Isn't the Goal**
- Industry reality: HITL is standard for production agents, not full automation
- Use cases: approval workflows, data validation, escalation, content review
- The interrupt() primitive: pausing graph execution at any point
- Command(resume=...): resuming execution with human input
- State preservation during interrupts: everything is persisted

**Tuesday - HITL Design Patterns**
- Pre-execution approval: "agent wants to do X, approve?"
- Post-generation review: "agent produced X, is this acceptable?"
- Data collection: interrupt to gather additional information from human
- Escalation: agent recognizes it can't handle the task, routes to human
- Multi-approval: sequential approvals from different stakeholders

**Wednesday - HITL Architecture for Production**
- Webhook-based notification: alert humans when approval is needed
- Timeout management: what happens when humans don't respond
- Approval queues: managing multiple pending interrupts
- Audit trail: logging all human decisions
- UI integration: building approval interfaces

**Thursday - Lab: Approval Workflow Agent**
- Build an agent with multiple approval checkpoints
- Implement pre-tool-execution approval for sensitive operations
- Add timeout with automatic escalation
- Build a simple web UI for the approval queue
- Implement audit logging for all human decisions

**Friday - Lab Review & HITL Architecture**
- Present approval workflow implementations
- Discussion: The UX of human-in-the-loop - minimizing human burden
- Trust calibration: when to require approval vs autonomous execution

**Required Reading:**
- LangGraph documentation: human-in-the-loop

---

### Week 35: Time Travel Debugging & Crash Recovery

**Monday - Time Travel: Rewinding Agent Execution**
- Every checkpoint is a snapshot: rewind to any previous state
- Forking: creating new execution branches from historical states
- Use cases: debugging failures, exploring alternative paths, undo actions
- Implementation: loading a specific checkpoint and invoking from there
- State inspection at any point in execution history

**Tuesday - Crash Recovery: Durability Guarantees**
- What happens when a server crashes mid-execution?
- Checkpoint-based recovery: resume from last completed node
- Idempotency requirements: nodes may re-execute after recovery
- External side effects: handling duplicate tool calls after recovery
- Database transaction semantics for checkpointing

**Wednesday - Debugging Production Agents**
- Trace-based debugging: reconstructing execution from LangSmith traces
- State-based debugging: inspecting state at each node via checkpoints
- Replay debugging: re-running from a specific checkpoint with modified state
- Error categorization: reasoning errors, tool errors, state errors
- Systematic debugging workflow for agent issues

**Thursday - Lab: Debuggable Agent Platform**
- Build an agent platform with comprehensive debugging capabilities
- Implement time travel: rewind and fork from any checkpoint
- Add crash recovery: simulate crashes and verify automatic resume
- Build a debugging dashboard showing state evolution
- Implement replay with state modification (inject corrected state)

**Friday - Lab Review & Production Debugging**
- Present debugging platform capabilities
- Discussion: Debugging strategies for non-deterministic systems
- The cost of debuggability: storage and performance implications

**Required Reading:**
- LangGraph documentation: time travel

---

### Week 36: Graph Migrations, Schema Evolution & Module Assessment

**Monday - Graph Topology Migrations**
- Adding nodes to running systems: forward compatibility
- Removing nodes: backward compatibility considerations
- Renaming nodes: migration strategies
- Constraints: interrupted threads limit what can change
- Deployment strategies: blue-green, canary for graph updates

**Tuesday - State Schema Evolution**
- Adding new state keys: default values for existing checkpoints
- Removing state keys: handling legacy data
- Type changes: migration functions for persisted state
- Versioned schemas: managing multiple schema versions simultaneously
- Testing schema migrations with existing checkpoint data

**Wednesday - Production Deployment Lifecycle**
- Development -> staging -> production pipeline for agents
- Feature flags for agent capabilities
- Gradual rollout: percentage-based traffic routing
- Rollback strategies: reverting to previous graph versions
- Monitoring during deployment: quality metrics, error rates

**Thursday - Lab: Agent Deployment Pipeline**
- Implement a deployment pipeline for a LangGraph agent
- Add schema migration support for state evolution
- Implement canary deployment with traffic splitting
- Build automated rollback on quality metric degradation
- Test the full lifecycle: develop, test, deploy, monitor, rollback

**Friday - Module 9 Capstone & Review**
- Present deployment pipeline implementations
- Module 9 assessment: Technical paper on production agent lifecycle management

**Module 9 Deliverable:** Agent deployment pipeline with migrations, canary deployment, and automated rollback. Technical paper (2,500 words) on production agent lifecycle management.

---

## Module 10: Multi-Agent Systems (Weeks 37-40)

### Week 37: Multi-Agent Architecture Fundamentals

**Monday - Why Multi-Agent? The Case for Specialization**
- Monolithic agents vs specialized agent teams
- 1,445% surge in multi-agent system interest (Gartner data)
- Analogies: microservices architecture, team-based software development
- Benefits: specialization, parallel execution, fault isolation, scalability
- Challenges: coordination overhead, state management, conflict resolution

**Tuesday - Paper: "Generative Agents: Interactive Simulacra of Human Behavior" (Park et al., 2023)**
- 25-agent simulation of human social behavior
- Architecture: memory stream, reflection, planning per agent
- Emergent social behaviors from individual agent interactions
- Memory retrieval: recency, importance, relevance scoring
- Discussion: What can this architecture teach us about production multi-agent systems?

**Wednesday - Multi-Agent Architecture Patterns**
- Supervisor/Worker: central orchestration with specialized workers
- Peer-to-peer: direct agent communication without central control
- Hierarchical: multi-level supervision (supervisors managing supervisors)
- Swarm: decentralized, shared workspace observation
- Debate: agents argue for different approaches, synthesizer picks best

**Thursday - Lab: Multi-Agent Architecture Comparison**
- Implement a task using supervisor, peer-to-peer, and swarm patterns
- Use the same task (research + writing + review) across all three
- Measure: task completion quality, latency, token usage, coordination overhead
- Implement basic inter-agent communication for each pattern
- Analyze which pattern works best for different task types

**Friday - Lab Review & Architecture Selection**
- Present comparison results
- Discussion: Architecture selection criteria for real-world scenarios
- The coordination overhead problem: when multi-agent hurts more than helps

**Required Reading:**
- Park et al., "Generative Agents: Interactive Simulacra of Human Behavior" (2023)
- Wu et al., "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (2023)

---

### Week 38: Supervisor Pattern - Design & Implementation

**Monday - The Supervisor Pattern in Depth**
- Supervisor responsibilities: task decomposition, delegation, result aggregation
- langgraph-supervisor package: create_supervisor() API
- Supervisor prompt engineering: how to instruct the orchestrator
- Worker agent design: focused tools, clear responsibilities
- Communication flow: supervisor -> worker -> supervisor -> (next worker | final answer)

**Tuesday - Supervisor Design Decisions**
- Worker selection strategy: LLM-based routing vs rule-based routing
- Worker capability description: impact on routing accuracy
- Context sharing between workers: what the supervisor passes along
- Error handling: what happens when a worker fails
- Supervisor bottleneck: scaling limits of central orchestration

**Wednesday - Advanced Supervisor Patterns**
- Supervisor with memory: learning from past delegations
- Dynamic worker registration: adding/removing workers at runtime
- Multi-round delegation: iterative refinement across workers
- Supervisor with human escalation: HITL for the orchestrator
- Supervisor observability: tracing delegation decisions

**Thursday - Lab: Production Supervisor Agent**
- Build a supervisor agent with 4+ specialized workers
- Workers: researcher, coder, reviewer, writer
- Implement tool isolation: each worker has distinct tools
- Add supervisor memory: track which workers succeed at which tasks
- Implement worker failure handling with retry and fallback

**Friday - Lab Review & Supervisor Effectiveness**
- Present supervisor agent implementations
- Discussion: The 15-worker limit - when supervisors become bottlenecks
- Strategies for scaling beyond a single supervisor

**Required Reading:**
- langgraph-supervisor documentation
- LangChain blog on multi-agent architectures

---

### Week 39: Swarm Pattern & Hierarchical Agent Teams

**Monday - The Swarm Pattern: Decentralized Agent Collaboration**
- Swarm philosophy: agents observe shared workspace and self-select tasks
- langgraph-swarm package: create_swarm() API
- Handoff mechanism: agents transferring control to other agents
- Shared state: workspace observation without central control
- Emergent behavior: how team behavior emerges from individual agent rules

**Tuesday - Hierarchical Agent Teams**
- Multi-level supervision: team leads managing specialists
- LangGraph implementation: nested graphs with supervisor nodes
- Cross-level communication: how information flows up and down
- Task decomposition across levels: strategic -> tactical -> operational
- Scaling properties of hierarchical architectures

**Wednesday - Cross-Framework Multi-Agent Landscape**
- AutoGen/AG2: conversational agent teams with GroupChat
- CrewAI: role-driven crews with sequential/hierarchical processes
- OpenAI Agents SDK: handoff-based agent teams
- Google Agent Development Kit: hierarchical agent trees
- LangGraph vs alternatives: architectural trade-offs

**Thursday - Lab: Hierarchical Agent System**
- Build a 3-level hierarchical agent system
- Top level: project manager agent
- Middle level: team lead agents (research lead, engineering lead)
- Bottom level: specialist agents (web researcher, data analyst, coder, tester)
- Implement task decomposition flowing down through levels
- Add cross-team communication for dependencies

**Friday - Lab Review & Multi-Agent Architecture**
- Present hierarchical system implementations
- Discussion: Complexity budget - when is multi-agent overkill?
- Debugging multi-agent systems: tracing across agent boundaries

**Required Reading:**
- LangGraph hierarchical agent teams tutorial
- langgraph-swarm documentation

---

### Week 40: Inter-Agent Communication & Coordination Strategies

**Monday - Agent-to-Agent Communication Protocols**
- State-based communication: shared state with reducers
- Message-passing: explicit messages between agents
- Shared memory: common workspace for reading and writing
- Event-driven: agents react to state change events
- A2A protocol: Google's inter-agent communication standard

**Tuesday - Paper: A2A Protocol Analysis**
- A2A architecture: Agent Cards, Tasks, Contexts
- Complementary relationship with MCP (tools vs agents)
- Agent discovery: how agents find and negotiate with each other
- Task lifecycle: creation, execution, streaming results
- Discussion: Will A2A become the standard for agent interoperability?

**Wednesday - Coordination Challenges in Multi-Agent Systems**
- Deadlock: agents waiting for each other indefinitely
- Livelock: agents continuously responding without progress
- Conflict resolution: agents disagree on approach
- Resource contention: multiple agents accessing shared resources
- Consensus mechanisms: voting, arbitration, priority-based

**Thursday - Lab: A2A-Inspired Agent Ecosystem**
- Build an agent ecosystem with capability-based discovery
- Implement agent cards (capability advertisement)
- Build task-based communication between agents
- Add conflict resolution for overlapping capabilities
- Test cross-agent coordination on complex tasks

**Friday - Module 10 Capstone & Review**
- Present agent ecosystem implementations
- Module 10 assessment: Technical paper on multi-agent coordination patterns

**Module 10 Deliverable:** Multi-agent ecosystem with supervisor, hierarchical, and swarm patterns. Technical paper (3,000 words) on multi-agent coordination patterns and their production trade-offs.

---

## Module 11: Memory Systems for Agents (Weeks 41-44)

### Week 41: Memory Taxonomy & Architecture

**Monday - The Memory Problem for Agents**
- Why stateless agents are insufficient for real-world applications
- Human memory analogy: working, episodic, semantic, procedural memory
- Agent memory requirements: conversation history, learned preferences, domain knowledge, skills
- Memory lifetime: within-task, within-session, cross-session, permanent
- Memory trade-offs: completeness vs relevance, freshness vs stability

**Tuesday - Paper: "Memory in the Age of AI Agents: A Survey" (2025)**
- Memory taxonomy for AI agents
- Working memory: bounded context window management
- Episodic memory: specific past experiences with temporal context
- Semantic memory: factual knowledge independent of specific episodes
- Procedural memory: compiled skills and habitual actions
- Discussion: How do memory architectures affect agent behavior?

**Wednesday - Memory Architecture Design**
- Short-term memory: conversation buffer with windowing/summarization
- Long-term memory: vector store-backed semantic recall
- Episodic memory: timestamped experiences with outcome tracking
- Procedural memory: tool use patterns and workflow templates
- Memory consolidation: episodic -> semantic (like human sleep)

**Thursday - Lab: Multi-Layer Memory System**
- Implement a memory system with 4 layers (working, episodic, semantic, procedural)
- Working: conversation buffer with automatic summarization at token limits
- Episodic: timestamped interaction records with outcome labels
- Semantic: vector store-backed fact retrieval
- Procedural: workflow templates learned from past successful executions
- Test cross-layer retrieval: query triggers appropriate memory layer

**Friday - Lab Review & Memory Effectiveness**
- Analyze memory system effectiveness across tasks
- Discussion: Memory decay and consolidation strategies
- The storage growth problem: when memory becomes too large

**Required Reading:**
- "Memory in the Age of AI Agents: A Survey" (2025)
- Park et al., "Generative Agents" (2023) - memory architecture section

---

### Week 42: LangGraph Store & Cross-Thread Memory

**Monday - The LangGraph Store Interface**
- Store vs checkpointer: cross-thread persistent memory vs per-thread state
- InMemoryStore: development and testing
- Database-backed stores: production persistence
- Key-value interface: put, get, search, delete
- Namespace design: organizing memory by type, user, domain

**Tuesday - Cross-Thread Memory Patterns**
- User profiles: persisting preferences across conversations
- Learned behaviors: remembering what worked for specific users
- Knowledge accumulation: building domain knowledge over time
- Tool configuration: remembering tool preferences and settings
- Shared knowledge: memory accessible across users (with access control)

**Wednesday - Memory-Augmented Agent Design**
- Injecting memory into agent context: when and how
- Memory retrieval strategies: recency, relevance, importance scoring
- Memory conflict resolution: when memories contradict current information
- Memory update policies: when to add, update, or remove memories
- The memory prompt: instructing agents to use and manage memory

**Thursday - Lab: Memory-Augmented Personal Agent**
- Build a personal agent that learns and remembers across sessions
- Implement user profile memory with preference tracking
- Add episodic memory for past interaction recall
- Implement memory-based personalization of responses
- Test: agent should improve over 10 conversations with the same user

**Friday - Lab Review & Personalization Through Memory**
- Demonstrate agent improvement across conversations
- Discussion: Privacy implications of persistent agent memory
- Memory deletion and the "right to be forgotten" in agent systems

**Required Reading:**
- LangGraph documentation: Store interface
- LangMem library documentation

---

### Week 43: Vector Store-Backed Memory & Semantic Recall

**Monday - Embedding-Based Memory Retrieval**
- Vector stores as long-term memory: storing and retrieving experiences
- Embedding conversations: what to embed (full conversation, summaries, key facts)
- Retrieval strategies: similarity search, MMR, filtered search
- Metadata-enhanced retrieval: combining semantic search with metadata filters
- Multi-index memory: separate indexes for different memory types

**Tuesday - Memory Formation: What to Remember**
- Automatic memory extraction: identifying memorable facts from conversations
- LLM-based memory formation: using models to decide what's worth storing
- Entity extraction: people, places, preferences, decisions
- Relationship extraction: connections between entities
- Memory deduplication: avoiding redundant memories

**Wednesday - Memory Integration with LangGraph**
- Injecting memories at graph entry: loading relevant context
- Memory updates during graph execution: capturing new information
- Memory-informed tool selection: using past tool success for routing
- Memory in multi-agent systems: shared vs private agent memories
- Production patterns: async memory writes to avoid latency impact

**Thursday - Lab: Knowledge-Accumulating Agent**
- Build an agent that builds domain expertise over time
- Implement automatic memory extraction from conversations
- Add entity and relationship extraction
- Build memory-informed tool selection
- Test: agent should demonstrate domain knowledge growth over 20 interactions

**Friday - Lab Review & Memory Scalability**
- Analyze knowledge accumulation effectiveness
- Discussion: Memory quality vs quantity - when more memories hurt performance
- Pruning strategies: removing stale or contradicted memories

**Required Reading:**
- Redis AI Agent Memory Architecture documentation

---

### Week 44: Advanced Memory Architectures & Module Assessment

**Monday - Advanced Memory Architectures**
- Multi-Layer Memory Frameworks (arXiv:2603.29194): working, episodic, semantic separation
- MIRIX-style systems: specialized memory modules with access policies
- Agentic Memory (arXiv:2601.01885): agents learning to manage their own memory
- Memory consolidation: automatic transformation of episodic to semantic memory
- Graph-based memory: knowledge graphs for structured memory

**Tuesday - Memory and Context Engineering**
- Memory as a context engineering component
- Dynamic memory injection based on query analysis
- Memory budgets: allocating context window space to memory
- Memory freshness: preferring recent memories vs established facts
- Memory verification: checking if memories are still accurate

**Wednesday - Production Memory Systems**
- Storage architecture: PostgreSQL, Redis, vector databases
- Memory indexing: embedding index + metadata index + full-text index
- Performance: async writes, batch operations, caching
- Privacy and access control: per-user memory isolation
- Monitoring: memory growth, retrieval quality, staleness

**Thursday - Lab: Production Memory Platform**
- Build a comprehensive memory platform for LangGraph agents
- Implement multi-layer memory with consolidation
- Add automatic memory formation and extraction
- Build memory administration tools (inspect, edit, delete memories)
- Performance optimization: async writes, caching, batch operations

**Friday - Module 11 Capstone & Review**
- Present memory platform implementations
- Module 11 assessment: Technical paper on agent memory architecture

**Module 11 Deliverable:** Production memory platform with multi-layer architecture, automatic formation, and administration tools. Technical paper (3,000 words) on agent memory architecture and its impact on agent performance.

---

## Module 12: Streaming, Async & Real-Time Systems (Weeks 45-48)

### Week 45: LangGraph Streaming Modes

**Monday - Streaming as a Production Requirement**
- Why streaming matters: user experience, perceived latency, real-time feedback
- LangGraph's 7 streaming modes: values, updates, messages, custom, checkpoints, tasks, debug
- Mode selection: which mode for which use case
- Combining multiple streaming modes
- v2 unified format: type-tagged chunks

**Tuesday - Token Streaming & Message Mode**
- stream_mode="messages": LLM token streaming through graphs
- Filtering by node: using langgraph_node metadata
- Tag-based filtering: suppressing internal nodes from streaming
- Custom tags: nostream, display tags
- Streaming through subgraphs

**Wednesday - Custom Streaming & Progress Indicators**
- get_stream_writer(): custom data injection into the stream
- Progress indicators: reporting task progress to clients
- Status updates: intermediate results before final answer
- Error streaming: communicating failures in real-time
- Streaming protocol design for client applications

**Thursday - Lab: Streaming Agent Platform**
- Build an agent with all streaming modes enabled
- Implement token streaming for LLM responses
- Add custom progress indicators for tool execution
- Build a terminal UI that displays streaming output
- Measure streaming latency: time-to-first-token

**Friday - Lab Review & Streaming Architecture**
- Present streaming implementations
- Discussion: Streaming reliability - handling connection drops
- Backpressure management in high-throughput streaming

**Required Reading:**
- LangGraph documentation: streaming

---

### Week 46: Async Patterns for Production Agents

**Monday - Async Python for Agent Systems**
- asyncio fundamentals review (for senior engineers: async patterns at scale)
- ainvoke, abatch, astream: async variants of all Runnable methods
- Concurrency in LangGraph: parallel node execution
- Event loop management in agent server contexts
- Python version considerations: 3.10 vs 3.11+ differences in asyncio

**Tuesday - Async Architecture for Agent Servers**
- FastAPI + LangGraph: async request handling
- Connection management: async database pools, async HTTP clients
- Concurrent agent executions: managing multiple graph instances
- Resource management: semaphores, connection limits, memory bounds
- Graceful shutdown: completing in-flight agent executions

**Wednesday - Callback Architecture**
- LangChain callback system: BaseCallbackHandler
- Non-blocking callbacks (default since v0.3)
- Async callbacks: awaiting in serverless contexts
- Custom callbacks: logging, monitoring, cost tracking
- astream_events: fine-grained async event streaming

**Thursday - Lab: Async Agent Server**
- Build a FastAPI server hosting a LangGraph agent
- Implement concurrent agent sessions with connection pooling
- Add WebSocket support for real-time streaming
- Implement graceful shutdown with in-flight execution completion
- Load test: measure concurrent session capacity

**Friday - Lab Review & Async Performance**
- Present async server implementations
- Discussion: Async pitfalls - when async makes things worse
- Thread safety in shared agent state

**Required Reading:**
- LangGraph async documentation
- FastAPI async patterns guide

---

### Week 47: Real-Time UI Integration & SSE

**Monday - Server-Sent Events (SSE) for Agent Streaming**
- SSE protocol: one-way server-to-client streaming over HTTP
- SSE vs WebSocket: when to use each
- LangGraph Platform SSE endpoints
- Client-side SSE handling: EventSource API
- Connection management: reconnection, heartbeats, timeout

**Tuesday - Building Agent UIs**
- Token-by-token rendering: streaming LLM responses to UI
- Status indicators: showing agent thinking, tool execution, waiting for approval
- Intermediate results: displaying progress before final answer
- Error handling in UI: communicating agent failures gracefully
- Conversation history: managing message display

**Wednesday - Production UI Architecture**
- Backend-for-frontend pattern for agent UIs
- Session management: mapping UI sessions to graph threads
- Optimistic updates: immediate UI response before agent completes
- Offline support: queuing requests when connection drops
- Multi-device synchronization: same conversation across devices

**Thursday - Lab: Real-Time Agent UI**
- Build a complete web UI for the streaming agent platform
- Implement SSE-based token streaming
- Add status indicators for agent thinking and tool execution
- Implement human-in-the-loop approval UI
- Add conversation history with thread management

**Friday - Lab Review & UI/UX for AI Agents**
- Present agent UI implementations
- Discussion: UX design for AI agents - setting expectations
- The trust calibration problem: how to communicate agent confidence

**Required Reading:**
- LangGraph Platform API documentation
- LangGraph Studio features overview

---

### Week 48: Semester 2 Capstone - Multi-Agent System

**Monday - Capstone Requirements & Architecture**
- Build a multi-agent system with:
  - Supervisor pattern with 3+ specialized workers
  - Persistent memory across sessions
  - Human-in-the-loop for sensitive operations
  - Full streaming to a web UI
  - Comprehensive evaluation suite
- Architecture design session

**Tuesday - Capstone Implementation Day 1**
- Agent graph architecture and state design
- Worker agent implementations with specialized tools
- Checkpointing and persistence setup

**Wednesday - Capstone Implementation Day 2**
- Multi-agent coordination logic
- Memory system integration
- Streaming pipeline implementation

**Thursday - Capstone Implementation Day 3**
- Web UI with real-time streaming
- Evaluation suite and quality metrics
- Performance optimization

**Friday - Semester 2 Capstone Presentations**
- 25-minute presentation per team/individual
- Live demo including streaming UI and HITL workflow
- Peer evaluation and feedback
- Semester 2 assessment finalization

**Semester 2 Capstone Deliverable:** Multi-agent system with supervisor coordination, persistent memory, HITL, streaming UI, and evaluation. Working code repository with comprehensive tests and documentation.

---

# SEMESTER 3: ADVANCED PATTERNS & PRODUCTION ENGINEERING

## Module 13: Advanced RAG Architectures (Weeks 49-52)

### Week 49: Self-RAG - Adaptive Retrieval

**Monday - Self-RAG: Models That Know When to Retrieve**
- The problem: not every query needs retrieval; retrieval can hurt some queries
- Self-RAG architecture: special reflection tokens for retrieval decisions
- Four reflection tokens: Retrieve, IsRel, IsSup, IsUse
- Training: fine-tuning models to generate reflection tokens
- Performance: when Self-RAG outperforms standard RAG

**Tuesday - Paper: "Self-RAG: Learning to Retrieve, Generate, and Critique" (Asai et al., 2023)**
- Architecture: retrieval decision, passage relevance, support assessment, utility assessment
- Critic model: evaluating each generated segment for faithfulness
- Training data generation with GPT-4 as annotator
- Benchmark results across knowledge-intensive tasks
- Discussion: Can reflection tokens be added to API-accessed models?

**Wednesday - Implementing Self-RAG with LangGraph**
- Graph design: query analysis -> retrieve decision -> (retrieve or skip) -> generate -> critique -> (accept or retry)
- LLM-based approximation of reflection tokens for API models
- Quality assessment node: faithfulness and relevance checking
- Adaptive retrieval: adjusting strategy based on query characteristics
- Fallback: what to do when retrieval consistently fails

**Thursday - Lab: Self-RAG System**
- Implement Self-RAG using LangGraph
- Build the retrieval decision node with confidence scoring
- Implement passage relevance assessment
- Add generation critique with faithfulness checking
- Benchmark: Self-RAG vs standard RAG on a curated test set

**Friday - Lab Review & Self-RAG Analysis**
- Compare Self-RAG vs standard RAG performance
- Discussion: The cost of self-assessment - when is it worth it?
- Identifying query types where Self-RAG excels

**Required Reading:**
- Asai et al., "Self-RAG: Learning to Retrieve, Generate, and Critique" (2023)

---

### Week 50: Corrective RAG & Adaptive RAG

**Monday - Corrective RAG: Quality-Gated Retrieval**
- CRAG architecture: assess retrieval quality before generation
- Three actions: Correct (use retrieved docs), Incorrect (web search fallback), Ambiguous (refine query)
- Knowledge refinement: extracting relevant passages from retrieved documents
- Web search augmentation: supplementing retrieval with live search
- Impact: significant hallucination reduction

**Tuesday - Paper: "Corrective Retrieval Augmented Generation" (Yan et al., 2024)**
- Lightweight retrieval evaluator for document quality assessment
- Knowledge refinement algorithm
- Performance on PopQA, Biography, PubHealth benchmarks
- Comparison with Self-RAG and standard RAG
- Discussion: How to build a reliable retrieval evaluator?

**Wednesday - Adaptive RAG: Query-Driven Strategy Selection**
- Unifying Self-RAG and CRAG with query analysis
- Query routing: simple (no retrieval) vs moderate (single retrieval) vs complex (multi-step)
- Dynamic strategy selection based on query characteristics
- Active retrieval: iterative retrieval with correction loops
- The Adaptive RAG graph: query classifier -> strategy router -> execution

**Thursday - Lab: Adaptive RAG System**
- Implement Adaptive RAG combining Self-RAG and CRAG approaches
- Build query complexity classifier
- Implement three retrieval strategies with routing
- Add web search fallback for retrieval failures
- Benchmark: Adaptive RAG vs Self-RAG vs CRAG vs standard RAG

**Friday - Lab Review & RAG Strategy Selection**
- Present comparative benchmark results
- Discussion: The complexity-quality trade-off in RAG architectures
- When simpler RAG is sufficient

**Required Reading:**
- Yan et al., "Corrective Retrieval Augmented Generation" (2024)

---

### Week 51: Graph RAG - Knowledge Graphs & Entity Extraction

**Monday - Graph RAG: Structured Knowledge for Retrieval**
- Why knowledge graphs: capturing relationships that vector search misses
- Graph RAG architecture: entity extraction -> graph construction -> graph-aware retrieval
- Knowledge graph construction: entities, relations, attributes, provenance
- Community detection: clustering related entities for summary-based retrieval
- Hybrid: combining graph traversal with vector search

**Tuesday - Paper: "From Local to Global: A Graph RAG Approach" (Edge et al., Microsoft, 2024)**
- Graph-based indexing for query-focused summarization
- Community-based summarization: building summaries at different graph granularities
- Local vs global queries: when graph structure helps most
- Performance comparison with traditional RAG on summarization tasks
- Discussion: Graph RAG for enterprise knowledge management

**Wednesday - Building Knowledge Graphs for RAG**
- Entity extraction: NER + LLM-based extraction
- Relationship extraction: pattern-based + LLM-based
- Graph storage: Neo4j, Amazon Neptune, property graphs
- Graph indexing: combining graph structure with text embeddings
- Maintaining graphs: incremental updates, conflict resolution

**Thursday - Lab: Graph RAG System**
- Build a Graph RAG system with Neo4j
- Implement LLM-based entity and relationship extraction
- Build a knowledge graph from a document corpus
- Implement hybrid retrieval: graph traversal + vector search
- Compare with vector-only RAG on relationship-heavy queries

**Friday - Lab Review & Graph RAG Trade-offs**
- Present Graph RAG system results
- Discussion: When graph RAG justifies the complexity
- Entity extraction quality as the bottleneck

**Required Reading:**
- Edge et al., "From Local to Global: A Graph RAG Approach" (2024)

---

### Week 52: Agentic RAG - Agent-Driven Retrieval

**Monday - Agentic RAG: The Agent as Retrieval Orchestrator**
- Embedding all four agentic patterns into the RAG pipeline
- Agent decides: what to retrieve, how to retrieve, when to stop
- Multi-source retrieval: databases, APIs, web, vector stores, knowledge graphs
- Dynamic query formulation: agent reformulates queries based on results
- Iterative deepening: agent decides when enough context has been gathered

**Tuesday - Paper: "Agentic Retrieval-Augmented Generation: A Survey" (arXiv:2501.09136, 2025)**
- Taxonomy of agentic RAG approaches
- Single-agent vs multi-agent RAG architectures
- Agent planning for retrieval: query decomposition and strategy selection
- Reflection in RAG: self-assessing retrieval and generation quality
- Discussion: Where is agentic RAG research heading?

**Wednesday - Building Agentic RAG with LangGraph**
- Graph design: query analysis -> retrieval planning -> multi-source retrieval -> quality assessment -> generation -> self-critique
- Tool suite: vector store search, web search, SQL query, API call, knowledge graph
- Agent-driven query reformulation: improving queries iteratively
- Source prioritization: learning which sources work for which query types
- Cost management: budget-aware retrieval (max tokens, max API calls)

**Thursday - Lab: Full Agentic RAG System**
- Build an agentic RAG system with 5 retrieval sources
- Implement agent-driven source selection and query planning
- Add iterative retrieval with quality assessment
- Implement cost budget management
- Benchmark against all previous RAG approaches (standard, Self, Corrective, Adaptive, Graph)

**Friday - Module 13 Capstone & Review**
- Present comprehensive RAG comparison results
- Module 13 assessment: Technical paper on RAG architecture evolution

**Module 13 Deliverable:** Agentic RAG system with multi-source retrieval, adaptive strategies, and cost management. Technical paper (3,000 words) comparing RAG architectures across accuracy, latency, cost, and complexity dimensions.

---

## Module 14: Production Deployment & Infrastructure (Weeks 53-56)

### Week 53: LangGraph Platform Architecture

**Monday - LangGraph Platform / LangSmith Deployment**
- Architecture: LangGraph Server, Studio, CLI, SDK
- Deployment tiers: Developer (free), Cloud, Hybrid (BYOC), Enterprise
- 30+ API endpoints for agent interaction
- Horizontal scaling for bursty, long-running agent traffic
- Built-in persistence and state management

**Tuesday - LangGraph Server Deep Dive**
- Server configuration and deployment
- API endpoints: streaming, HITL, assistant management
- Authentication and authorization
- Multi-tenant deployment: isolating agent instances
- Health monitoring and auto-scaling

**Wednesday - LangGraph Studio & Development Workflow**
- Visual IDE for graph debugging
- Real-time workflow visualization
- Trajectory inspection and branching
- Step-by-step state inspection
- Development-to-production workflow

**Thursday - Lab: Deploy to LangGraph Platform**
- Package a LangGraph agent for platform deployment
- Configure LangGraph Server locally (Developer tier)
- Deploy and test via SDK and API endpoints
- Test HITL workflows through the platform API
- Monitor with LangSmith integration

**Friday - Lab Review & Platform Architecture**
- Present deployment implementations
- Discussion: Self-hosted vs managed deployment trade-offs
- Cost analysis: platform fees vs infrastructure management

**Required Reading:**
- LangGraph Platform documentation

---

### Week 54: Scaling, Durability & Connection Management

**Monday - Horizontal Scaling Architecture**
- Scaling challenges for stateful agents
- Load balancing with session affinity
- Shared persistence layer: PostgreSQL as the coordination point
- Worker process management and auto-scaling
- Queue-based task distribution for long-running agents

**Tuesday - Durable Execution Patterns**
- What "durable execution" means: surviving server crashes, restarts, deployments
- Checkpoint-based recovery at scale
- Idempotency requirements for durable tool execution
- Exactly-once vs at-least-once semantics for agent actions
- External side effect management: preventing duplicate emails, API calls

**Wednesday - Connection Management for Production**
- PostgreSQL connection pooling: asyncpg pools, PgBouncer
- Redis connection management for caching layers
- External API connection management: shared clients, keep-alive
- Database migration and schema management at scale
- Backup and disaster recovery for agent state

**Thursday - Lab: Scalable Agent Infrastructure**
- Build a horizontally scalable agent deployment
- Implement PostgreSQL with connection pooling
- Add Redis caching layer for frequent queries
- Test under load: simulate concurrent users
- Implement health checks and readiness probes

**Friday - Lab Review & Scaling Strategies**
- Present load testing results
- Discussion: Cost of scaling - when to optimize vs when to scale
- Identifying bottlenecks in agent infrastructure

**Required Reading:**
- PostgreSQL connection pooling documentation
- LangGraph Platform scaling guide

---

### Week 55: LLM Gateways, Model Routing & Fallback Strategies

**Monday - LLM Gateways: The Middleware Layer**
- What LLM gateways provide: unified interface, routing, caching, observability
- LiteLLM: open-source, 100+ LLM providers via OpenAI format
- Portkey: conditional routing, automatic fallbacks, load balancing
- Bifrost: Go-based, dual-layer caching, budget hierarchy
- Selection criteria: cost, complexity, feature requirements

**Tuesday - Model Routing Strategies**
- Complexity-based routing: simple queries -> cheap models, complex -> expensive
- Cost-based routing: budget allocation across model tiers
- Latency-based routing: SLA-driven model selection
- Capability-based routing: tool calling, vision, long context
- A/B testing: comparing model performance in production

**Wednesday - Fallback, Retry & Circuit Breaker Patterns**
- Model fallback chains: with_fallbacks() in LangChain
- Provider fallback: same capability, different provider
- Graceful degradation: reduced capability when primary model unavailable
- Circuit breaker pattern: preventing cascade failures
- Rate limiting: respecting provider quotas

**Thursday - Lab: Intelligent Model Router**
- Build a model routing system with multiple strategies
- Implement complexity-based routing with query analysis
- Add fallback chains across providers
- Implement circuit breaker for provider outages
- Measure: cost savings, latency improvements, quality impact

**Friday - Lab Review & Routing Economics**
- Present model routing implementations
- Discussion: The 75% multi-model reality - managing model diversity
- Cost attribution: tracking spend by feature, user, model

**Required Reading:**
- Helicone LLM Gateway comparison report

---

### Week 56: CI/CD for LLM Applications & Module Assessment

**Monday - CI/CD Pipeline Design for Agent Systems**
- The agent deployment pipeline: build, test, evaluate, deploy, monitor
- Evaluation as a CI gate: quality thresholds that block deployment
- Prompt regression testing: detecting quality degradation
- Infrastructure testing: verifying agent behavior on new infrastructure
- Deployment strategies: blue-green, canary, gradual rollout

**Tuesday - GitHub Actions for Agent CI/CD**
- Workflow design: lint -> unit test -> integration test -> evaluate -> deploy
- LangSmith integration in CI: running evaluation suites
- Cost management: budgeted test runs
- Artifact management: versioned prompts, model configs, evaluation datasets
- Rollback triggers: automated rollback on quality degradation

**Wednesday - Monitoring and Alerting in Production**
- Key metrics: latency (p50/p95/p99), error rate, token usage, cost
- Quality metrics: evaluation scores on production traffic (online evaluation)
- Alert design: meaningful alerts vs noise
- Incident response: runbooks for common agent failures
- Post-mortem process for agent incidents

**Thursday - Lab: Complete CI/CD Pipeline**
- Build a full CI/CD pipeline with GitHub Actions
- Implement evaluation gates with configurable thresholds
- Add automated rollback on quality degradation
- Build monitoring dashboard with alerting
- Test the full lifecycle: commit -> test -> evaluate -> deploy -> monitor

**Friday - Module 14 Capstone & Review**
- Present CI/CD pipeline implementations
- Module 14 assessment: Technical paper on production agent infrastructure

**Module 14 Deliverable:** Complete CI/CD pipeline with evaluation gates, monitoring, and automated rollback. Technical paper (3,000 words) on production agent infrastructure architecture.

---

## Module 15: Safety, Guardrails & Ethical AI (Weeks 57-60)

### Week 57: Alignment Theory & Practice

**Monday - The Alignment Problem for AI Agents**
- From model alignment to agent alignment: new challenges
- Specification gaming: agents optimizing for wrong objectives
- Goal misgeneralization: agents that work in training but not deployment
- Oversight and control: maintaining human authority over autonomous agents
- The alignment tax: safety costs in capability and latency

**Tuesday - Paper: "Training a Helpful and Harmless Assistant" (Bai et al., Anthropic, 2022)**
- Foundational RLHF methodology for assistant alignment
- Helpful vs harmless: the tension and how to balance
- Human preference data collection and quality
- Reward model training and failure modes
- Discussion: Is alignment a solved problem?

**Wednesday - DPO, Constitutional AI & Practical Alignment**
- DPO in practice: simpler training, comparable results
- Constitutional AI: scalable safety through self-critique
- Phase 1: model generates and critiques against a constitution
- Phase 2: RLAIF using AI preference judgments
- Implications for agent design: embedding principles in system prompts

**Thursday - Lab: Safety-Constrained Agent**
- Build an agent with explicit safety constraints
- Implement constitutional principles as system prompt guidelines
- Add self-critique layer: agent evaluates its own responses against principles
- Test against adversarial inputs (prompt injection attempts)
- Measure: safety improvement vs capability reduction

**Friday - Lab Review & Alignment in Practice**
- Present safety-constrained agent implementations
- Discussion: The alignment tax in production systems
- When safety constraints prevent useful agent behavior

**Required Reading:**
- Bai et al., "Training a Helpful and Harmless Assistant with RLHF" (2022)

---

### Week 58: Runtime Guardrails - NeMo, Llama Guard & Custom

**Monday - Guardrails: Runtime Safety for Production Agents**
- Why model alignment alone is insufficient: runtime checks are necessary
- Five rail types: input, dialog, retrieval, output, execution
- NVIDIA NeMo Guardrails: open-source, programmable guardrails
- Colang: the domain-specific language for defining guard flows
- Integration with LangChain and LangGraph

**Tuesday - Llama Guard & Safety Classification**
- Llama Guard: safety classification for LLM inputs and outputs
- Safety taxonomy: 23 categories, 9 languages
- Fine-tuning safety classifiers for domain-specific requirements
- Multi-layer safety: input filter -> agent -> output filter
- Performance: 84.2% harmful content classification accuracy

**Wednesday - Custom Guardrails Design**
- PII detection and redaction: regex + NER + LLM-based
- Topic guardrails: keeping agents on-task
- Factual grounding: verifying claims against retrieved sources
- Rate limiting: preventing abuse of agent capabilities
- Audit logging: complete record of guardrail activations

**Thursday - Lab: Multi-Layer Guardrails System**
- Build a comprehensive guardrails system for a LangGraph agent
- Implement: input validation, PII detection, topic enforcement, output safety
- Integrate NeMo Guardrails or build equivalent custom guardrails
- Test against adversarial attack suite (prompt injection, jailbreak attempts)
- Measure: detection rates, false positive rates, latency impact

**Friday - Lab Review & Guardrails Architecture**
- Present guardrails implementations
- Discussion: The false positive problem - when guardrails block legitimate use
- Guardrails as middleware: composable safety layers

**Required Reading:**
- NeMo Guardrails documentation
- Llama Guard paper

---

### Week 59: Red-Teaming, Adversarial Testing & Bias Mitigation

**Monday - Red-Teaming AI Agents**
- What is AI red-teaming: systematic adversarial testing
- Prompt injection: direct and indirect injection attacks
- Jailbreaking: bypassing safety constraints
- Data exfiltration: extracting sensitive information from context
- Tool abuse: manipulating agents into harmful tool use

**Tuesday - Automated Red-Teaming**
- Using LLMs to generate adversarial inputs
- Promptfoo: open-source CLI for prompt testing and red-teaming
- Giskard: ML testing framework with adversarial capabilities
- Attack taxonomies: OWASP Top 10 for LLM Applications
- Continuous red-teaming: integrating adversarial testing into CI/CD

**Wednesday - Bias Detection & Mitigation**
- Sources of bias in LLM agents: training data, prompt design, tool selection
- Measuring bias: demographic parity, equalized odds, calibration
- Mitigation strategies: diverse evaluation datasets, bias-aware prompting
- Fairness metrics in evaluation pipelines
- Regulatory requirements: EU AI Act implications for agent systems

**Thursday - Lab: Adversarial Testing Suite**
- Build an automated adversarial testing suite
- Implement prompt injection attacks (10+ variants)
- Add jailbreak testing with known and generated attacks
- Implement bias testing across demographic categories
- Generate adversarial test reports with recommendations

**Friday - Lab Review & Security Architecture**
- Present adversarial testing results
- Discussion: The adversarial arms race - will attacks always outpace defenses?
- Defense in depth: layered security for agent systems

**Required Reading:**
- OWASP Top 10 for LLM Applications
- EU AI Act summary (agent-relevant sections)

---

### Week 60: Hallucination Detection & Module Assessment

**Monday - Hallucination: The Core Reliability Challenge**
- Hallucination types: factual, faithful (relative to context), fabricated (invented)
- Industry impact: $250M+ annual losses from hallucination-related incidents
- Detection approaches: self-consistency, retrieval verification, uncertainty quantification
- Prevention: grounding (RAG), constrained generation, citation requirements
- Correction: post-generation verification pipelines

**Tuesday - Hallucination Detection Methods**
- Self-consistency check: generate N times, compare for agreement
- Retrieval-based verification: check claims against retrieved sources
- NLI-based detection: natural language inference for claim verification
- Confidence calibration: do model confidence scores predict accuracy?
- Multi-model verification: cross-checking with independent models

**Wednesday - Building Trustworthy Agents**
- Citation requirements: agents must cite sources for claims
- Uncertainty communication: agents expressing confidence levels
- Claim decomposition: breaking complex claims into verifiable atoms
- Human-in-the-loop for high-stakes decisions
- The trust calibration problem: when to trust agent output

**Thursday - Lab: Hallucination-Resistant Agent**
- Build an agent with comprehensive hallucination mitigation
- Implement claim extraction and source verification
- Add self-consistency checking with multiple generations
- Build confidence scoring for agent responses
- Measure: hallucination rate reduction vs latency cost

**Friday - Module 15 Capstone & Review**
- Present hallucination-resistant agent implementations
- Module 15 assessment: Technical paper on agent safety architecture

**Module 15 Deliverable:** Agent with multi-layer guardrails, adversarial testing suite, and hallucination mitigation. Technical paper (3,000 words) on production agent safety architecture.

---

## Module 16: Evaluation at Scale (Weeks 61-64)

### Week 61: RAGAS Deep Dive

**Monday - RAGAS: Metrics for RAG Evaluation**
- Faithfulness: is the answer grounded in retrieved context?
- Answer Relevancy: does the answer address the question?
- Context Precision: how much of the retrieved context is relevant?
- Context Recall: is all necessary information retrieved?
- Noise Sensitivity: how does irrelevant context affect answers?

**Tuesday - RAGAS Implementation & Calibration**
- Setting up RAGAS evaluation pipelines
- Building evaluation datasets: automatic and manual
- Calibrating RAGAS metrics against human judgments
- Identifying metric thresholds for different use cases
- RAGAS extensions: agentic workflows, multimodal evaluation

**Wednesday - Component-Level RAG Evaluation**
- Retrieval evaluation: precision@k, recall@k, MRR, NDCG
- Generation evaluation: BLEU, ROUGE, BERTScore (traditional), LLM-based (modern)
- End-to-end vs component evaluation: when each matters
- Error attribution: is the problem retrieval or generation?
- Evaluation-driven debugging workflow

**Thursday - Lab: RAGAS Evaluation Platform**
- Build a comprehensive RAGAS evaluation platform
- Implement all core metrics with test datasets
- Add metric calibration against human judgment
- Build evaluation history tracking for regression detection
- Integrate with CI/CD for automated evaluation

**Friday - Lab Review & Evaluation Strategy**
- Present evaluation platform implementations
- Discussion: Metric correlation with user satisfaction
- When metrics disagree: meta-evaluation strategies

**Required Reading:**
- RAGAS documentation and paper
- DeepEval documentation

---

### Week 62: LLM-as-Judge - Design, Calibration & Reliability

**Monday - LLM-as-Judge: Using Models to Evaluate Models**
- Why LLM judges: scalable, flexible, human-aligned (up to 85%)
- Judge architecture: pointwise scoring, pairwise comparison, reference-based
- G-Eval: chain-of-thought evaluation with custom criteria
- Position bias, verbosity bias, self-enhancement bias in judges
- Inter-judge reliability: Cohen's Kappa, Krippendorff's Alpha

**Tuesday - Designing Custom LLM Judges**
- Criteria definition: what makes output "good" for your domain
- Rubric design: clear scoring guidelines for the judge
- Few-shot examples for the judge: calibrating scoring behavior
- Multi-criteria evaluation: separate judges for different quality dimensions
- Judge prompt engineering: specificity and consistency

**Wednesday - Judge Calibration & Meta-Evaluation**
- Human evaluation baselines: collecting ground truth judgments
- Calibrating judges against human judgments: correlation analysis
- Meta-evaluation: evaluating the evaluator
- Judge ensemble: multiple judges for more reliable scores
- Confidence intervals for judge scores

**Thursday - Lab: Custom LLM Judge Framework**
- Build a configurable LLM-as-Judge framework
- Implement pointwise and pairwise evaluation modes
- Add rubric-based evaluation with custom criteria
- Build judge calibration pipeline against human labels
- Measure inter-judge agreement and reliability metrics

**Friday - Lab Review & Judge Reliability**
- Present judge framework implementations
- Discussion: The circular problem - AI judging AI
- When to invest in human evaluation vs LLM judges

**Required Reading:**
- Zheng et al., "Judging LLM-as-a-Judge" (2023) - NeurIPS
- Liu et al., "G-Eval: NLG Evaluation using GPT-4" (2023) - EMNLP

---

### Week 63: Online Evaluation & Drift Detection

**Monday - Online Evaluation: Monitoring Quality in Production**
- Offline vs online evaluation: development vs production
- Scoring production traffic: sampling strategies and costs
- Quality drift: when model/data changes degrade performance
- User feedback signals: explicit ratings, implicit signals (retry, abandon)
- The feedback loop: production evaluation informing development

**Tuesday - Drift Detection & Alerting**
- Statistical drift detection methods: KS test, PSI, CUSUM
- Semantic drift: changes in query distribution
- Quality drift: degradation in evaluation metrics over time
- Model drift: provider model updates changing behavior
- Alert design: meaningful alerts vs alert fatigue

**Wednesday - A/B Testing for LLM Applications**
- A/B testing infrastructure for agents
- Traffic splitting: random, user-based, feature-based
- Metrics for A/B testing: quality scores, latency, user engagement
- Statistical significance: sample size requirements for LLM A/B tests
- Multi-armed bandits: adaptive experimentation

**Thursday - Lab: Online Evaluation System**
- Build an online evaluation system for a production agent
- Implement production traffic sampling and scoring
- Add drift detection with automated alerting
- Build A/B testing infrastructure for prompt variants
- Create dashboard: quality over time, drift alerts, A/B test results

**Friday - Lab Review & Production Evaluation**
- Present online evaluation systems
- Discussion: The cost of continuous evaluation
- Balancing evaluation coverage with production latency

**Required Reading:**
- LangSmith online evaluation documentation

---

### Week 64: Custom Evaluation Frameworks & Module Assessment

**Monday - Building Domain-Specific Evaluation**
- Why generic metrics are insufficient for specialized domains
- Custom metric design: defining quality for your use case
- Domain expert involvement: capturing expert quality criteria
- Composite metrics: combining multiple dimensions into a single score
- Evaluation dataset curation: expert-annotated test sets

**Tuesday - Evaluation for Multi-Agent Systems**
- What to evaluate: individual agents, coordination, end-to-end
- Measuring coordination quality: are agents collaborating effectively?
- Attribution: which agent caused the failure?
- Multi-agent benchmarks and evaluation protocols
- Evaluation overhead in complex multi-agent systems

**Wednesday - The Evaluation Lifecycle**
- Design -> Build -> Calibrate -> Deploy -> Monitor -> Iterate
- Evaluation as a product: maintaining and improving evaluation over time
- Evaluation versioning: tracking metric evolution
- Evaluation documentation: what decisions metrics are informing
- The evaluation team: roles and responsibilities

**Thursday - Lab: Complete Evaluation Platform**
- Build a comprehensive evaluation platform covering:
  - RAGAS metrics for RAG
  - Custom LLM judges for domain quality
  - Online evaluation with drift detection
  - A/B testing framework
  - Dashboard with historical trends

**Friday - Module 16 Capstone & Review**
- Present evaluation platform implementations
- Module 16 assessment: Technical paper on LLM application evaluation architecture

**Module 16 Deliverable:** Complete evaluation platform with offline/online evaluation, custom judges, drift detection, and A/B testing. Technical paper (3,000 words) on evaluation architecture for production LLM applications.

---

## Module 17: Interoperability Protocols & Cost Engineering (Weeks 65-68)

### Week 65: MCP Deep Dive - Server Implementation & Security

**Monday - MCP Server Architecture**
- Server lifecycle: initialization, capability negotiation, operation, shutdown
- Transport mechanisms: stdio for local, Streamable HTTP for remote
- Tool definition: name, description, input schema, handler
- Resource exposure: URIs, MIME types, content delivery
- Prompt templates: reusable prompt definitions

**Tuesday - MCP Security Model**
- OAuth 2.0 integration: MCP servers as Resource Servers
- RFC 8707 Resource Indicators for token scope
- Authorization boundaries: what servers can and cannot access
- Supply chain security: trusting third-party MCP servers
- Audit logging for MCP server operations

**Wednesday - Advanced MCP Patterns**
- Multi-server architectures: composing capabilities from multiple servers
- Server discovery and registry patterns
- Dynamic capability negotiation: servers that adapt their offerings
- Caching MCP server responses
- MCP server monitoring and observability

**Thursday - Lab: Production MCP Server**
- Build a production-grade MCP server with 5+ tools
- Implement OAuth 2.0 authentication
- Add resource endpoints for data access
- Implement comprehensive error handling and logging
- Build integration tests with multiple MCP clients

**Friday - Lab Review & MCP in Practice**
- Present MCP server implementations
- Discussion: MCP adoption challenges and ecosystem maturity
- The future of MCP under Linux Foundation governance

**Required Reading:**
- MCP Specification (2025-11-25 revision)

---

### Week 66: A2A Protocol & Cross-Framework Interoperability

**Monday - A2A Protocol: Agent-to-Agent Communication**
- A2A architecture: Agent Cards, Tasks, Contexts, Streaming
- How A2A complements MCP: tools (MCP) vs agents (A2A)
- Agent discovery: Agent Cards as capability advertisements
- Task lifecycle: creation, execution, status updates, results
- Security: signed agent cards, authentication between agents

**Tuesday - Cross-Framework Interoperability**
- LangGraph agents communicating with AutoGen agents
- CrewAI integration with LangGraph supervisors
- OpenAI Agents SDK alongside LangGraph workers
- The standardization challenge: different state models, different coordination patterns
- Building bridges: adapter patterns for cross-framework communication

**Wednesday - Building Agent Ecosystems**
- Enterprise agent registry: managing organization-wide agents
- Capability-based routing: directing tasks to the right agent
- Agent versioning and deployment across teams
- Shared tool registries: MCP servers as shared infrastructure
- Governance: who can deploy agents, what they can access

**Thursday - Lab: Multi-Framework Agent Ecosystem**
- Build an ecosystem with LangGraph + one other framework
- Implement agent discovery using A2A-inspired Agent Cards
- Build task routing across framework boundaries
- Add monitoring and tracing across the ecosystem
- Test cross-framework coordination on complex tasks

**Friday - Lab Review & Ecosystem Architecture**
- Present multi-framework ecosystem implementations
- Discussion: Will the agent ecosystem converge on standards?
- The interoperability tax: when standards add more overhead than value

**Required Reading:**
- A2A Protocol specification
- "MCP vs A2A: Clearly Explained" (Clarifai)

---

### Week 67: Inference Optimization & Cost Engineering

**Monday - Inference Optimization Landscape**
- vLLM: PagedAttention, continuous batching, 60-80% memory savings
- SGLang: temporal optimization, kernel fusion, speculative decoding
- Speculative decoding: draft model + verification for faster inference
- KV cache management: LMCache for cache offloading and sharing
- GPU optimization: tensor parallelism, pipeline parallelism

**Tuesday - Semantic Caching**
- How semantic caching works: embedding queries, similarity threshold
- Cache hit rates: up to 95% for repetitive workloads
- Cache invalidation strategies: TTL, manual, semantic drift
- Multi-layer caching: exact match + semantic + response caching
- Cache warming: pre-populating cache for common queries

**Wednesday - Cost Management & Attribution**
- Token economics: cost per input token vs output token across providers
- Cost attribution: per-user, per-feature, per-team tracking
- Budget management: spend limits, alerts, automatic throttling
- Prompt optimization: reducing tokens without losing quality
- Model routing for cost: cheap model first, expensive only when needed

**Thursday - Lab: Cost-Optimized Agent Infrastructure**
- Build a cost optimization layer for agent infrastructure
- Implement semantic caching with configurable similarity thresholds
- Add cost attribution and tracking per request
- Build budget management with automatic throttling
- Measure: cost reduction vs quality impact

**Friday - Lab Review & Cost Engineering**
- Present cost optimization implementations
- Discussion: The cost-quality Pareto frontier
- Predicting agent costs for budget planning

**Required Reading:**
- vLLM blog: "Anatomy of vLLM"
- "LLM Cost Optimization Guide" (FutureAGI)

---

### Week 68: Performance Optimization & Module Assessment

**Monday - Latency Optimization**
- Time-to-first-token (TTFT) vs total generation time
- Latency breakdown: network + queue + inference + post-processing
- Streaming to mask latency: start displaying before generation completes
- Parallel tool execution: reducing sequential tool call latency
- Pre-computation: anticipating likely next queries

**Tuesday - Throughput Optimization**
- Batching: grouping requests for efficient GPU utilization
- Queue management: priority queues, fair scheduling
- Horizontal scaling: auto-scaling based on queue depth
- Rate limiting: protecting infrastructure from traffic spikes
- Load shedding: graceful degradation under extreme load

**Wednesday - Profiling & Bottleneck Identification**
- LangSmith trace analysis: identifying slow nodes
- Database query profiling: slow checkpointing operations
- External API profiling: identifying slow tool calls
- Memory profiling: identifying memory leaks in long-running agents
- Systematic optimization: measure, identify, fix, verify

**Thursday - Lab: Performance-Optimized Agent**
- Profile an existing agent to identify bottlenecks
- Implement targeted optimizations based on profiling data
- Add parallel tool execution where tools are independent
- Implement request batching for high-throughput scenarios
- Benchmark: measure improvement in latency and throughput

**Friday - Module 17 Capstone & Review**
- Present performance optimization results
- Module 17 assessment: Technical paper on agent infrastructure optimization

**Module 17 Deliverable:** Cost-optimized, performance-tuned agent infrastructure. Technical paper (3,000 words) on performance and cost optimization for production agents.

---

## Module 18: Semester 3 Integration & Capstone (Weeks 69-72)

### Week 69: Advanced Structured Output & Schema Engineering

**Monday - Complex Schema Patterns**
- Deeply nested Pydantic models for complex output
- Union types and discriminated unions
- Streaming structured output: partial JSON parsing
- Schema versioning for evolving output formats
- Cross-provider schema compatibility

**Tuesday - Constrained Decoding for Self-Hosted Models**
- Outlines: grammar-constrained generation from Pydantic models
- Guidance: template-based constrained generation
- vLLM structured output support
- Performance comparison: constrained vs unconstrained generation
- When to use constrained decoding vs API-based structured output

**Wednesday - Validation Pipelines**
- Multi-stage validation: syntax -> schema -> semantic -> business rules
- Retry strategies: simple retry, targeted retry with error feedback
- Partial extraction: getting useful data from imperfect outputs
- Validation monitoring: tracking validation failure rates
- Schema optimization: simplifying schemas for better LLM compliance

**Thursday - Lab: Advanced Structured Output System**
- Build a comprehensive structured output system
- Implement complex nested schemas with validation
- Add streaming structured output with incremental parsing
- Build retry pipeline with error-specific feedback
- Benchmark reliability across schema complexity levels

**Friday - Lab Review & Schema Engineering**
- Present structured output systems
- Discussion: The reliability ceiling for structured output
- When to simplify the schema vs improve the prompt

---

### Week 70: Capstone Planning & Architecture

**Monday - Semester 3 Capstone Requirements**
- Build a production-grade agent system that demonstrates:
  - Advanced RAG (at least 2 techniques from Module 13)
  - Production deployment (Module 14 patterns)
  - Safety and guardrails (Module 15)
  - Comprehensive evaluation (Module 16)
  - Cost and performance optimization (Module 17)
- Architecture design and review session

**Tuesday - Architecture Design Workshop**
- Component selection and justification
- Data flow design and state management
- Integration points and external dependencies
- Failure mode analysis and recovery strategies
- Performance and cost projections

**Wednesday - Design Review**
- Present architecture designs for peer review
- Critical analysis: identify risks and gaps
- Incorporate feedback into final design

**Thursday - Implementation Sprint Start**
- Core infrastructure setup
- Basic graph implementation
- Persistence layer configuration

**Friday - Implementation Progress Check**
- Progress review and blocker identification
- Technical discussion on implementation challenges

---

### Week 71: Capstone Implementation

**Monday-Friday - Focused Implementation Sprint**
- Advanced RAG implementation
- Safety and guardrails integration
- Evaluation suite development
- Performance optimization
- Daily stand-ups and progress reviews

---

### Week 72: Semester 3 Capstone Presentations

**Monday - Capstone Polish & Preparation**
- Final testing and bug fixes
- Documentation and presentation preparation
- Performance benchmarking

**Tuesday - Implementation Finalization**
- Final code review and cleanup
- Evaluation results compilation
- Demo preparation

**Wednesday - Capstone Presentations (Part 1)**
- 30-minute presentations with live demos
- Peer evaluation and Q&A

**Thursday - Capstone Presentations (Part 2)**
- Remaining presentations
- Cross-project analysis and discussion

**Friday - Semester 3 Wrap-Up**
- Semester 3 assessment finalization
- Feedback and retrospective
- Preview of Semester 4 research topics

**Semester 3 Capstone Deliverable:** Production-grade agent system with advanced RAG, safety guardrails, comprehensive evaluation, and cost/performance optimization. Full code repository, evaluation results report, and technical documentation.

---

# SEMESTER 4: RESEARCH FRONTIERS & CAPSTONE

## Module 19: Fine-Tuning & Model Adaptation (Weeks 73-76)

### Week 73: LoRA & Parameter-Efficient Fine-Tuning

**Monday - Why Fine-Tune? When Prompting Isn't Enough**
- The capability spectrum: prompting -> few-shot -> fine-tuning -> pre-training
- Use cases for fine-tuning: domain specialization, format compliance, behavioral adjustment
- Full fine-tuning vs parameter-efficient methods
- Industry data: 33% deploy fine-tuned models, 57% use base models + prompt engineering + RAG
- Cost-benefit analysis of fine-tuning

**Tuesday - Paper: "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021)**
- Low-rank decomposition of weight updates
- Mathematical foundation: W + delta_W = W + BA where B and A are low-rank
- Rank selection: how rank affects quality and efficiency
- QLoRA: 4-bit quantization + LoRA for consumer hardware
- Discussion: LoRA as the default fine-tuning approach

**Wednesday - Fine-Tuning Pipeline Architecture**
- Data preparation: format, quality, deduplication, balance
- Training configuration: learning rate, epochs, warmup, scheduling
- Evaluation during training: validation loss, task-specific metrics
- Infrastructure: GPU selection, distributed training, cloud options
- Deployment: serving fine-tuned models with vLLM/SGLang

**Thursday - Lab: Fine-Tune a Model with LoRA**
- Fine-tune an open model (Llama 3 or Mistral) with LoRA
- Prepare domain-specific training data
- Configure training with Hugging Face transformers + PEFT
- Evaluate: compare base model vs fine-tuned on domain tasks
- Deploy the fine-tuned model with vLLM

**Friday - Lab Review & Fine-Tuning Trade-offs**
- Present fine-tuning results
- Discussion: When fine-tuning is worth the investment
- Catastrophic forgetting and alignment preservation

**Required Reading:**
- Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)

---

### Week 74: Domain-Specific Fine-Tuning & RAFT

**Monday - Domain Adaptation Strategies**
- Continued pre-training on domain data
- Instruction tuning for domain-specific tasks
- Preference optimization for domain-aligned behavior
- Multi-task fine-tuning: teaching multiple capabilities
- Data synthesis: generating training data with stronger models

**Tuesday - Paper: "RAFT: Adapting Language Model to Domain Specific RAG" (Zhang et al., 2024)**
- Fine-tuning specifically for RAG contexts
- Training with distractor documents: teaching models to ignore irrelevant context
- Chain-of-thought generation from retrieved documents
- Performance comparison with standard RAG on domain tasks
- Discussion: RAFT as a production technique for specialized RAG

**Wednesday - Data Engineering for Fine-Tuning**
- Training data collection: existing data, expert annotation, synthetic generation
- Data quality assessment: deduplication, consistency, bias detection
- Format standards: conversation format, instruction format, preference pairs
- Data augmentation: paraphrasing, back-translation, context variation
- Dataset versioning and reproducibility

**Thursday - Lab: RAFT Implementation**
- Implement RAFT: fine-tune for domain-specific RAG
- Generate training data with distractor documents
- Fine-tune and evaluate on domain RAG tasks
- Compare: RAFT vs standard RAG vs fine-tuned model without RAG
- Analyze: which documents cause the most hallucination

**Friday - Lab Review & Domain Adaptation**
- Present RAFT results
- Discussion: The fine-tuning vs RAG decision tree
- When to combine both approaches

**Required Reading:**
- Zhang et al., "RAFT: Adapting Language Model to Domain Specific RAG" (2024)

---

### Week 75: Evaluation of Fine-Tuned Models & Alignment Verification

**Monday - Evaluating Fine-Tuned Models**
- Pre-training evaluation: perplexity, downstream benchmarks
- Task-specific evaluation: domain-relevant metrics
- Alignment evaluation: safety, helpfulness, harmlessness
- Regression testing: ensuring fine-tuning didn't break capabilities
- A/B testing fine-tuned vs base models in production

**Tuesday - Alignment Preservation During Fine-Tuning**
- The alignment tax of fine-tuning: does domain training undo safety?
- Measuring alignment drift: safety benchmarks before/after
- Techniques: mixing safety data into fine-tuning, alignment-preserving loss
- Constitutional AI as a post-fine-tuning safety check
- Regulatory considerations: ensuring fine-tuned models meet safety standards

**Wednesday - Model Merging & Composition**
- Model merging techniques: TIES, DARE, linear interpolation
- Merging LoRA adapters for multi-capability models
- Task-specific adapter switching at inference time
- Model composition: combining specialized capabilities
- When to merge vs when to route between models

**Thursday - Lab: Fine-Tuning Evaluation Pipeline**
- Build a comprehensive evaluation pipeline for fine-tuned models
- Implement domain task evaluation
- Add alignment verification benchmarks
- Test adapter merging and switching
- Compare all configurations on a standardized benchmark

**Friday - Lab Review & Fine-Tuning Decisions**
- Present evaluation pipeline results
- Discussion: The decision framework for fine-tuning
- Module 19 assessment preparation

---

### Week 76: Module 19 Assessment & Research Methods

**Monday - Research Methodology for AI Agent Systems**
- Experimental design for non-deterministic systems
- Statistical methods: bootstrap, permutation tests for LLM output
- Benchmark design: representative, fair, reproducible
- Ablation studies: systematic component contribution analysis
- Reporting standards: what to include in AI systems research papers

**Tuesday - Literature Review Methodology**
- Systematic literature review process
- Key conferences: NeurIPS, ICML, ICLR, ACL, EMNLP, AAAI
- Key journals: JMLR, TACL, TMLR
- ArXiv tracking: staying current with pre-prints
- Critical reading: evaluating claims and methodology

**Wednesday - Technical Writing for AI Research**
- Paper structure: abstract, introduction, related work, method, experiments, analysis, conclusion
- Writing clear method sections: reproducibility requirements
- Presenting experimental results: tables, charts, statistical significance
- The related work section: positioning your contribution
- Common pitfalls in AI paper writing

**Thursday - Lab: Research Paper Draft**
- Write a 4-page research-style paper on a fine-tuning topic
- Include: motivation, method, experiments, results, analysis
- Implement proper statistical reporting
- Include reproducibility section (code, data, configuration)
- Peer review exchange

**Friday - Module 19 Capstone & Review**
- Present research papers with peer feedback
- Module 19 assessment finalization

**Module 19 Deliverable:** Fine-tuned model with LoRA/RAFT, comprehensive evaluation pipeline, and research paper. Technical paper (4,000 words) in conference format.

---

## Module 20: Reasoning, Planning & Advanced Cognition (Weeks 77-80)

### Week 77: Reasoning Models & Test-Time Compute Scaling

**Monday - The Reasoning Revolution**
- Test-time compute scaling: spending more inference compute for better answers
- OpenAI o1, o3: thinking before answering
- DeepSeek-R1: open-source reasoning with reinforcement learning
- The "thinking" paradigm: extended chain-of-thought at inference time
- Scaling laws for inference: does more thinking always help?

**Tuesday - Deep Dive: How Reasoning Models Work**
- Hidden reasoning traces: internal CoT that users don't see
- Reinforcement learning for reasoning: training models to think better
- GRPO (Group Relative Policy Optimization): DeepSeek's approach
- Process reward models: rewarding individual reasoning steps
- Outcome reward models: rewarding only final answers

**Wednesday - Integrating Reasoning Models into Agent Systems**
- When to use reasoning models vs standard models in agents
- Cost implications: reasoning tokens are expensive
- Routing: simple queries to fast models, complex to reasoning models
- Reasoning model strengths: math, code, planning, complex analysis
- Limitations: latency, cost, over-thinking simple tasks

**Thursday - Lab: Reasoning-Enhanced Agent**
- Build an agent that dynamically routes to reasoning models
- Implement query complexity analysis for routing
- Compare: standard model agent vs reasoning model agent vs hybrid
- Measure: accuracy improvement, latency increase, cost impact
- Identify task types where reasoning models provide the most value

**Friday - Lab Review & Reasoning Economics**
- Present comparison results
- Discussion: The future of reasoning - will all models think?
- Cost-quality optimization for reasoning-enhanced agents

**Required Reading:**
- DeepSeek-R1 technical report
- OpenAI o1 system card

---

### Week 78: Tree Search for Agents - LATS & Monte Carlo Methods

**Monday - Search Algorithms for LLM Agents**
- Why search: exploring multiple paths to find better solutions
- Monte Carlo Tree Search (MCTS): the algorithm behind AlphaGo
- Adapting MCTS for LLM agents: nodes as states, edges as actions
- Language Agent Tree Search (LATS): combining reflection with tree search
- Beam search, best-first search, A* for agent planning

**Tuesday - Paper: "Language Agent Tree Search" (Zhou et al., 2023)**
- LATS architecture: selection, expansion, evaluation, simulation, backpropagation
- Using LLM as value function for state evaluation
- Reflection-based learning: using failed paths to improve future exploration
- Performance on HotpotQA, programming, web navigation
- Discussion: Computational cost of tree search for practical agents

**Wednesday - Implementing Search-Based Agents**
- LangGraph implementation: tree search as a graph pattern
- State management: tracking explored paths and their evaluations
- Pruning strategies: limiting exploration to promising branches
- Parallelization: exploring multiple branches concurrently
- Budget management: limiting search depth and breadth

**Thursday - Lab: LATS Agent**
- Implement LATS for a complex multi-step task
- Build MCTS with LLM-based state evaluation
- Add reflection: use failed paths to improve future exploration
- Implement budget-aware search (max nodes, max depth)
- Compare: LATS vs ReAct vs Plan-and-Execute on hard tasks

**Friday - Lab Review & Search Trade-offs**
- Present LATS implementation results
- Discussion: When is search worth the computational cost?
- The exploration-exploitation trade-off for agents

**Required Reading:**
- Zhou et al., "Language Agent Tree Search Unifies Reasoning, Acting, and Planning" (2023)

---

### Week 79: Mixture of Experts & Efficient Architectures

**Monday - Mixture of Experts (MoE) Architecture**
- Conditional computation: activating only relevant parameters
- MoE architecture: router + expert modules
- Leading MoE models: Mixtral (8x7B), DeepSeek-V3 (MoE architecture)
- Training MoE models: load balancing, expert utilization
- Inference efficiency: fewer active parameters per token

**Tuesday - Efficient Model Architectures for Agent Systems**
- Model distillation: compressing large models into smaller ones
- Quantization: INT8, INT4, GPTQ, AWQ for reduced memory
- Pruning: removing unnecessary weights
- Architecture search: finding optimal model configurations
- Implications for agent deployment: cost vs capability trade-offs

**Wednesday - Agent-Specific Model Selection**
- Model selection by agent role: different models for different workers
- Latency-sensitive roles: fast models for real-time interaction
- Accuracy-sensitive roles: large models for complex reasoning
- Cost profiles: optimizing total system cost across agents
- Dynamic model switching: changing models based on load/budget

**Thursday - Lab: Multi-Model Agent System**
- Build an agent system using 3+ different models for different roles
- Implement dynamic model selection based on task characteristics
- Add model-specific prompt optimization (each model has tailored prompts)
- Measure: system quality vs cost across different model configurations
- Find the optimal model assignment for cost-quality balance

**Friday - Lab Review & Model Diversity**
- Present multi-model system results
- Discussion: The future of model architecture for agents
- Will specialized models replace general-purpose ones?

**Required Reading:**
- Mixtral technical report
- DeepSeek-V3 technical report

---

### Week 80: Meta-Cognition & Module Assessment

**Monday - Agents That Reason About Reasoning**
- Meta-cognition: monitoring and controlling one's own thinking processes
- Confidence estimation: can agents know what they don't know?
- Strategy selection: agents choosing their reasoning approach
- Error detection: agents recognizing when they're failing
- Learning to reason: improving reasoning strategies over time

**Tuesday - Self-Improving Agent Systems**
- Prompt self-optimization: agents improving their own prompts
- Workflow self-modification: agents restructuring their graph
- Experience replay: learning from past successes and failures
- Curriculum learning: gradually increasing task complexity
- Limitations: the bootstrapping problem and safety concerns

**Wednesday - The Future of Agent Cognition**
- World models: agents that simulate consequences before acting
- Compositional reasoning: combining sub-skills for novel tasks
- Continual learning: agents that improve without retraining
- Collaborative cognition: multi-agent reasoning as a cognitive architecture
- The path from current agents to more capable systems

**Thursday - Lab: Meta-Cognitive Agent**
- Build an agent with confidence estimation and strategy selection
- Implement: confidence scoring, strategy routing, error detection
- Add experience replay: store and learn from past executions
- Test: agent should improve on repeated similar tasks
- Measure: improvement rate, confidence calibration accuracy

**Friday - Module 20 Capstone & Review**
- Present meta-cognitive agent implementations
- Module 20 assessment: Research paper on advanced agent cognition

**Module 20 Deliverable:** Meta-cognitive agent with reasoning model integration, search-based planning, and self-improvement capabilities. Research paper (4,000 words) on advanced agent cognition.

---

## Module 21: Emerging Architectures & Multi-Modal Agents (Weeks 81-84)

### Week 81: Computer Use Agents & GUI Interaction

**Monday - Computer Use: Agents That See and Click**
- Anthropic's Computer Use Tool: direct GUI interaction
- Screen understanding: parsing visual information from screenshots
- Action planning: translating intentions into click/type/scroll sequences
- Coordination: multiple screens, multiple applications
- Safety concerns: agents with system access

**Tuesday - GUI Agent Architecture**
- Perception: screenshot analysis with vision models
- Grounding: mapping visual elements to coordinates
- Planning: multi-step action sequences for complex tasks
- Execution: simulating mouse/keyboard input
- Verification: checking if actions achieved desired outcome

**Wednesday - Building GUI Agents**
- LangGraph implementation: observe -> plan -> act -> verify loop
- Screenshot processing: region detection, text extraction (OCR)
- Action space: click, type, scroll, drag, keyboard shortcuts
- Error recovery: detecting stuck states and adjusting
- Safety: restricted action spaces, approval for sensitive operations

**Thursday - Lab: Computer Use Agent**
- Build a GUI agent for a specific application domain
- Implement screenshot processing and element detection
- Build action planning and execution
- Add verification and error recovery
- Test: complete a multi-step task autonomously

**Friday - Lab Review & Computer Use Analysis**
- Present computer use agent implementations
- Discussion: The reliability challenge for GUI agents
- When is computer use appropriate vs API integration?

**Required Reading:**
- Anthropic Computer Use documentation

---

### Week 82: Multi-Modal Agents - Vision, Audio & Video

**Monday - Multi-Modal LLM Capabilities**
- Vision: image understanding, chart analysis, document processing
- Audio: speech recognition, audio analysis
- Video: temporal understanding, action recognition
- Multi-modal reasoning: combining information across modalities
- Provider capabilities: GPT-4V, Claude vision, Gemini multi-modal

**Tuesday - Multi-Modal Agent Architecture**
- Multi-modal input processing: converting diverse inputs to LLM-compatible format
- Cross-modal reasoning: using visual information to guide text reasoning
- Multi-modal tool output: agents that generate images, audio, charts
- Memory for multi-modal agents: storing and retrieving visual/audio memories
- Evaluation: metrics for multi-modal agent performance

**Wednesday - Document Understanding Agents**
- Processing complex documents: forms, invoices, contracts, scientific papers
- Table extraction and understanding
- Chart and graph interpretation
- Multi-page document reasoning
- Integration with RAG for document-heavy workflows

**Thursday - Lab: Multi-Modal Document Agent**
- Build an agent that processes complex multi-modal documents
- Implement: image analysis, table extraction, chart interpretation
- Add document-level reasoning across pages
- Integrate with RAG for document retrieval
- Test on a diverse document corpus

**Friday - Lab Review & Multi-Modal Future**
- Present multi-modal agent implementations
- Discussion: The vision-language gap - when visual understanding fails
- Future: video understanding agents

---

### Week 83: Embodied Agents & Simulation Environments

**Monday - Embodied Agents: Beyond Text**
- What are embodied agents: agents that interact with environments
- Simulation environments: gaming, robotics, virtual worlds
- Voyager (Wang et al., 2023): open-ended agent with curriculum learning
- Skill libraries: accumulated abilities for reuse
- Transfer: from simulation to real-world applications

**Tuesday - Paper: "Voyager: An Open-Ended Embodied Agent" (Wang et al., 2023)**
- Automatic curriculum: agent proposes its own exploration tasks
- Skill library: code-based skills stored and retrieved for reuse
- Iterative prompting: automatic error correction for generated code
- Performance: continuous learning without parameter updates
- Discussion: Lessons for non-embodied agent design

**Wednesday - Simulation for Agent Development**
- Why simulation: safe, fast, repeatable environment for agent testing
- Building test environments for agents
- Scenario generation: creating diverse test scenarios automatically
- Performance metrics: task completion, efficiency, safety
- Transfer gap: when simulation performance doesn't predict production

**Thursday - Lab: Agent in Simulated Environment**
- Build a simulated environment for agent testing
- Implement an agent that learns to navigate the environment
- Add skill accumulation: agent builds a library of reusable actions
- Test: agent should improve across episodes
- Analyze: what skills generalize vs what's environment-specific

**Friday - Lab Review & Simulation-to-Production**
- Present simulated environment agents
- Discussion: Simulation as a development tool for production agents
- The gap between controlled environments and real-world complexity

**Required Reading:**
- Wang et al., "Voyager: An Open-Ended Embodied Agent with Large Language Models" (2023)

---

### Week 84: Research Roadmap & Module Assessment

**Monday - The Future of Agent Engineering**
- Research frontiers: continual learning, compositional reasoning, world models
- Industry trajectory: coding agents, research agents, enterprise agents
- Infrastructure evolution: MCP, A2A, standardized deployment
- Safety evolution: formal verification, capability control, oversight mechanisms
- The 5-year horizon: where agent engineering is heading

**Tuesday - Open Problems in Agent Research**
- Long-horizon planning: agents that plan over hours/days
- Robust tool use: handling tool failures and unexpected outputs gracefully
- Multi-agent coordination at scale: beyond small teams
- Evaluation of open-ended agent tasks
- Agent alignment: ensuring agents remain aligned during autonomous operation

**Wednesday - Publication Targets & Research Strategy**
- Target venues: NeurIPS, ICML, ICLR, ACL, EMNLP, AAAI
- Workshop vs main conference submissions
- Reproducibility requirements and code sharing
- Collaboration strategies: academic + industry research
- Building a research portfolio

**Thursday - Lab: Research Proposal Development**
- Develop a research proposal for a novel agent system
- Include: problem statement, approach, expected contribution, evaluation plan
- Write a 2-page extended abstract
- Peer review and feedback

**Friday - Module 21 Capstone & Review**
- Present research proposals
- Module 21 assessment: Research proposal + implementation prototype

**Module 21 Deliverable:** Multi-modal or embodied agent prototype, research proposal with 2-page extended abstract, and implementation code.

---

## Module 22-24: Final Capstone Project (Weeks 85-96)

### Phase 1: Proposal & Design (Weeks 85-88)

**Week 85: Capstone Topic Selection & Literature Review**
- Monday: Capstone project requirements and scope definition
- Tuesday: Literature review for selected topic
- Wednesday: Problem statement refinement and novelty identification
- Thursday: Initial architecture brainstorming
- Friday: Peer feedback on project ideas

**Week 86: Architecture Design & Proposal Writing**
- Monday: Detailed system architecture design
- Tuesday: Component specification and technology selection
- Wednesday: Evaluation plan: metrics, datasets, baselines
- Thursday: Writing the formal proposal document (10-15 pages)
- Friday: Proposal review workshop

**Week 87: Proposal Defense & Revision**
- Monday: Proposal presentations (Part 1)
- Tuesday: Proposal presentations (Part 2)
- Wednesday: Feedback synthesis and revision planning
- Thursday: Revised proposal submission
- Friday: Implementation planning and task breakdown

**Week 88: Infrastructure Setup & Prototyping**
- Monday: Development environment setup
- Tuesday: Core infrastructure (databases, APIs, CI/CD)
- Wednesday: Initial prototype of key components
- Thursday: Integration testing of prototype
- Friday: Sprint planning for implementation phase

### Phase 2: Implementation (Weeks 89-92)

**Week 89: Core Implementation Sprint 1**
- Monday-Friday: Primary system implementation
  - Core agent graph architecture
  - State management and persistence
  - Tool implementations
  - Daily stand-ups and progress reviews

**Week 90: Core Implementation Sprint 2**
- Monday-Friday: Continued implementation
  - Advanced features (RAG, multi-agent, memory)
  - Integration with external systems
  - Error handling and recovery
  - Daily stand-ups and progress reviews

**Week 91: Evaluation & Testing**
- Monday: Evaluation suite implementation
- Tuesday: Baseline comparison experiments
- Wednesday: Ablation studies
- Thursday: Performance profiling and optimization
- Friday: Mid-point review presentation

**Week 92: Mid-Point Review & Course Correction**
- Monday: Mid-point presentations (Part 1)
- Tuesday: Mid-point presentations (Part 2)
- Wednesday: Feedback integration and plan revision
- Thursday: Priority adjustments based on review
- Friday: Sprint planning for final phase

### Phase 3: Refinement & Defense (Weeks 93-96)

**Week 93: Advanced Implementation & Hardening**
- Monday-Friday: Final features and hardening
  - Production deployment
  - Safety and guardrails
  - Cost optimization
  - Comprehensive testing

**Week 94: Documentation & Technical Writing**
- Monday: System documentation and API reference
- Tuesday: Results compilation and analysis
- Wednesday: Writing the final report (conference paper format, 8-12 pages)
- Thursday: Results visualization and presentation design
- Friday: Writing review and revision

**Week 95: Final Polish & Practice**
- Monday: Final code review and cleanup
- Tuesday: Code quality standards verification (SOLID, DRY, KISS, YAGNI)
- Wednesday: Presentation practice and timing
- Thursday: Dry run defense with mock questions
- Friday: Final preparation

**Week 96: Capstone Defense**
- Monday: Defense presentations (Part 1) - 40 minutes each (25 presentation + 15 Q&A)
- Tuesday: Defense presentations (Part 2)
- Wednesday: Defense presentations (Part 3)
- Thursday: Industry panel review (invited industry professionals evaluate projects)
- Friday: Program graduation, retrospective, and celebration

---

## Final Capstone Requirements

**Deliverables:**
1. **Production System:** Working agent system demonstrating mastery of course concepts
2. **Code Repository:** Clean, tested, documented code following SOLID/DRY/KISS/YAGNI principles
3. **Technical Paper:** 8-12 page paper in conference format (NeurIPS/ICML style)
4. **Defense Presentation:** 25-minute presentation with live demo
5. **Evaluation Report:** Comprehensive evaluation with baselines, ablations, and statistical analysis

**Technical Requirements:**
- Python 3.12+, type-annotated, linted (ruff), formatted (black)
- Minimum 80% test coverage
- CI/CD pipeline with evaluation gates
- LangSmith integration for observability
- Production deployment configuration
- Comprehensive documentation

**Evaluation Criteria:**
| Criterion | Weight | Description |
|-----------|--------|-------------|
| Technical Depth | 25% | Sophisticated use of LangChain/LangGraph concepts |
| Novelty | 20% | Original contribution or novel combination of techniques |
| Code Quality | 15% | Adherence to engineering principles, test coverage, documentation |
| Evaluation Rigor | 15% | Comprehensive evaluation with appropriate metrics and baselines |
| Paper Quality | 15% | Clear writing, proper structure, sound methodology |
| Defense | 10% | Presentation clarity, demo quality, response to questions |

---

## Required Reading List (Complete)

### Foundational Papers (Must Read)
1. Vaswani et al., "Attention Is All You Need" (2017)
2. Brown et al., "Language Models are Few-Shot Learners" (2020)
3. Ouyang et al., "Training language models to follow instructions with human feedback" (2022)
4. Wei et al., "Chain-of-Thought Prompting Elicits Reasoning" (2022)
5. Yao et al., "ReAct: Synergizing Reasoning and Acting" (2022)
6. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (2020)
7. Rafailov et al., "Direct Preference Optimization" (2023)
8. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)

### Agent Architecture Papers
9. Shinn et al., "Reflexion: Language Agents with Verbal Reinforcement Learning" (2023)
10. Park et al., "Generative Agents: Interactive Simulacra of Human Behavior" (2023)
11. Schick et al., "Toolformer: Language Models Can Teach Themselves to Use Tools" (2023)
12. Yao et al., "Tree of Thoughts: Deliberate Problem Solving" (2023)
13. Wang et al., "Self-Consistency Improves Chain of Thought Reasoning" (2022)
14. Zhou et al., "Language Agent Tree Search" (2023)
15. Wang et al., "Voyager: An Open-Ended Embodied Agent" (2023)

### RAG Papers
16. Karpukhin et al., "Dense Passage Retrieval for Open-Domain QA" (2020)
17. Asai et al., "Self-RAG: Learning to Retrieve, Generate, and Critique" (2023)
18. Yan et al., "Corrective Retrieval Augmented Generation" (2024)
19. Edge et al., "From Local to Global: A Graph RAG Approach" (2024)
20. Zhang et al., "RAFT: Adapting Language Model to Domain Specific RAG" (2024)
21. Gao et al., "Precise Zero-Shot Dense Retrieval without Relevance Labels" (HyDE, 2022)

### Alignment & Safety Papers
22. Bai et al., "Training a Helpful and Harmless Assistant with RLHF" (2022)
23. Bai et al., "Constitutional AI: Harmlessness from AI Feedback" (2022)

### Evaluation Papers
24. Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023)
25. Liu et al., "G-Eval: NLG Evaluation using GPT-4" (2023)

### Scaling & Architecture Papers
26. Kaplan et al., "Scaling Laws for Neural Language Models" (2020)
27. Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022)

### Surveys (Reference)
28. Xi et al., "The Rise and Potential of Large Language Model Based Agents: A Survey" (2023)
29. "Agentic Retrieval-Augmented Generation: A Survey" (2025)
30. "Memory in the Age of AI Agents: A Survey" (2025)

---

## Repository Structure

```
langchain-langgraph-guide/
├── docs/
│   ├── COURSE_PLAN.md              # This document
│   ├── RESEARCH_REPORT.md          # Ecosystem research report
│   └── readings/                   # Supplementary reading materials
├── src/
│   ├── semester_1/
│   │   ├── module_01_transformers/
│   │   ├── module_02_langchain_core/
│   │   ├── module_03_prompt_engineering/
│   │   ├── module_04_rag_foundations/
│   │   ├── module_05_tools_integration/
│   │   └── module_06_evaluation/
│   ├── semester_2/
│   │   ├── module_07_langgraph_fundamentals/
│   │   ├── module_08_agent_patterns/
│   │   ├── module_09_persistence_hitl/
│   │   ├── module_10_multi_agent/
│   │   ├── module_11_memory_systems/
│   │   └── module_12_streaming_async/
│   ├── semester_3/
│   │   ├── module_13_advanced_rag/
│   │   ├── module_14_production_deployment/
│   │   ├── module_15_safety_guardrails/
│   │   ├── module_16_evaluation_scale/
│   │   ├── module_17_interop_cost/
│   │   └── module_18_capstone/
│   ├── semester_4/
│   │   ├── module_19_finetuning/
│   │   ├── module_20_reasoning_planning/
│   │   ├── module_21_emerging_architectures/
│   │   └── module_22_24_final_capstone/
│   └── shared/
│       ├── utils/                  # Shared utilities
│       ├── evaluation/             # Evaluation frameworks
│       └── infrastructure/         # Shared infrastructure code
├── tests/
│   ├── unit/
│   ├── integration/
│   └── evaluation/
├── scripts/
│   ├── setup.sh                    # Environment setup
│   └── evaluate.sh                 # Run evaluation suites
├── .github/
│   └── workflows/
│       ├── ci.yml                  # CI pipeline
│       └── evaluate.yml            # Evaluation pipeline
├── pyproject.toml                  # Project configuration
├── README.md                       # Project overview
└── CLAUDE.md                       # AI assistant context
```
