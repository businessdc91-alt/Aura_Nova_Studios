/**
 * API Integration Middleware
 * Handles routing between frontend and Google AI services
 * Manages credentials, rate limiting, caching, and session state
 * 
 * This is the bridge between your Next.js app and the AI ecosystem
 */

import { NextRequest, NextResponse } from 'next/server';

export interface AIRequest {
  taskType: 'generate' | 'review' | 'explain' | 'refactor' | 'suggest' | 'collaborate';
  prompt: string;
  context?: string;
  language?: string;
  complexity?: 'simple' | 'moderate' | 'complex' | 'enterprise';
  sessionId?: string;
  userId?: string;
}

export interface AIResponse {
  success: boolean;
  modelUsed: string;
  content: string;
  reasoning?: string;
  metadata: {
    tokensUsed: number;
    latency: number;
    cost: number;
  };
  error?: string;
}

// ============== RATE LIMITING ==============

class RateLimiter {
  private limits: Map<string, { count: number; resetTime: number }> = new Map();
  private readonly WINDOW_MS = 60000; // 1 minute
  private readonly MAX_REQUESTS = 100; // Per minute

  isAllowed(userId: string): boolean {
    const now = Date.now();
    const userLimit = this.limits.get(userId);

    if (!userLimit || now > userLimit.resetTime) {
      this.limits.set(userId, { count: 1, resetTime: now + this.WINDOW_MS });
      return true;
    }

    if (userLimit.count >= this.MAX_REQUESTS) {
      return false;
    }

    userLimit.count++;
    return true;
  }

  getRemaining(userId: string): number {
    const userLimit = this.limits.get(userId);
    return userLimit ? Math.max(0, this.MAX_REQUESTS - userLimit.count) : this.MAX_REQUESTS;
  }
}

const rateLimiter = new RateLimiter();

// ============== REQUEST CACHING ==============

interface CachedResponse {
  content: string;
  timestamp: number;
  ttl: number;
}

class ResponseCache {
  private cache: Map<string, CachedResponse> = new Map();
  private readonly DEFAULT_TTL = 3600000; // 1 hour

  get(key: string): string | null {
    const cached = this.cache.get(key);
    if (!cached) return null;

    const now = Date.now();
    if (now > cached.timestamp + cached.ttl) {
      this.cache.delete(key);
      return null;
    }

    return cached.content;
  }

  set(key: string, content: string, ttl = this.DEFAULT_TTL): void {
    this.cache.set(key, {
      content,
      timestamp: Date.now(),
      ttl,
    });
  }

  generateKey(req: AIRequest): string {
    return `${req.taskType}:${req.prompt.substring(0, 50)}:${req.language}`;
  }
}

const responseCache = new ResponseCache();

// ============== API ROUTE HANDLERS ==============

/**
 * POST /api/ai/generate
 * Routes to appropriate AI model based on request complexity
 */
export async function handleAIRequest(req: NextRequest, aiRequest: AIRequest): Promise<AIResponse> {
  const userId = req.headers.get('x-user-id') || 'anonymous';

  // Check rate limit
  if (!rateLimiter.isAllowed(userId)) {
    return {
      success: false,
      modelUsed: 'error',
      content: '',
      error: 'Rate limit exceeded. Max 100 requests per minute.',
      metadata: { tokensUsed: 0, latency: 0, cost: 0 },
    };
  }

  // Check cache first
  const cacheKey = responseCache.generateKey(aiRequest);
  const cached = responseCache.get(cacheKey);
  if (cached) {
    return {
      success: true,
      modelUsed: 'cache',
      content: cached,
      metadata: { tokensUsed: 0, latency: 1, cost: 0 },
    };
  }

  const startTime = performance.now();

  try {
    // Route to appropriate model
    const response = await routeToModel(aiRequest);
    const latency = performance.now() - startTime;

    // Cache successful response
    if (response.success) {
      responseCache.set(cacheKey, response.content);
    }

    return {
      ...response,
      metadata: {
        ...response.metadata,
        latency,
      },
    };
  } catch (error: any) {
    return {
      success: false,
      modelUsed: 'error',
      content: '',
      error: error.message || 'Unknown error',
      metadata: { tokensUsed: 0, latency: performance.now() - startTime, cost: 0 },
    };
  }
}

/**
 * Route request to appropriate Google AI model
 */
async function routeToModel(aiRequest: AIRequest): Promise<AIResponse> {
  // Determine best model for this task
  const model = selectModel(aiRequest);

  switch (model) {
    case 'gemini-pro':
      return await callGeminiAPI(aiRequest);

    case 'vertex-ai':
      return await callVertexAPI(aiRequest);

    case 'aura-gemma3':
      return await callAuraAPI(aiRequest);

    default:
      throw new Error(`Unknown model: ${model}`);
  }
}

/**
 * Model selection logic
 */
function selectModel(aiRequest: AIRequest): string {
  switch (aiRequest.complexity) {
    case 'simple':
      return 'gemini-pro';

    case 'moderate':
      return aiRequest.taskType === 'suggest' ? 'aura-gemma3' : 'gemini-pro';

    case 'complex':
    case 'enterprise':
      return 'vertex-ai';

    default:
      return 'gemini-pro';
  }
}

/**
 * Call Gemini 1.5 Pro API
 */
async function callGeminiAPI(aiRequest: AIRequest): Promise<AIResponse> {
  const apiKey = process.env.NEXT_PUBLIC_GEMINI_API_KEY;
  if (!apiKey) throw new Error('Gemini API key not configured');

  const systemPrompt = getSystemPrompt(aiRequest.taskType, aiRequest.language);

  const response = await fetch(
    'https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-pro:generateContent',
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-goog-api-key': apiKey,
      },
      body: JSON.stringify({
        system: [{ text: systemPrompt }],
        contents: [
          {
            parts: [
              {
                text: aiRequest.context
                  ? `Context:\n${aiRequest.context}\n\nRequest:\n${aiRequest.prompt}`
                  : aiRequest.prompt,
              },
            ],
          },
        ],
        generationConfig: {
          temperature: 0.7,
          maxOutputTokens: 4096,
        },
      }),
    }
  );

  if (!response.ok) {
    throw new Error(`Gemini API error: ${response.statusText}`);
  }

  const data = await response.json();
  const content = data.candidates?.[0]?.content?.parts?.[0]?.text || '';
  const tokensUsed = data.usageMetadata?.totalTokenCount || 0;

  return {
    success: true,
    modelUsed: 'gemini-1.5-pro',
    content,
    metadata: {
      tokensUsed,
      latency: 0,
      cost: calculateGeminiCost(tokensUsed),
    },
  };
}

/**
 * Call Vertex AI API
 */
async function callVertexAPI(aiRequest: AIRequest): Promise<AIResponse> {
  const projectId = process.env.NEXT_PUBLIC_GCP_PROJECT_ID;
  if (!projectId) throw new Error('GCP Project ID not configured');

  const systemPrompt = getSystemPrompt(aiRequest.taskType, aiRequest.language);

  // In production, use @google-cloud/vertexai package
  // This is a simplified example
  const response = await fetch(
    `https://us-central1-aiplatform.googleapis.com/v1/projects/${projectId}/locations/us-central1/publishers/google/models/text-bison:predict`,
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${await getVertexAccessToken()}`,
      },
      body: JSON.stringify({
        instances: [
          {
            prompt: `${systemPrompt}\n\nRequest: ${aiRequest.prompt}`,
            context: aiRequest.context,
          },
        ],
        parameters: {
          temperature: 0.3,
          maxOutputTokens: 8192,
          topP: 0.95,
          topK: 40,
        },
      }),
    }
  );

  if (!response.ok) {
    throw new Error(`Vertex API error: ${response.statusText}`);
  }

  const data = await response.json();
  const content = data.predictions?.[0]?.content || '';

  return {
    success: true,
    modelUsed: 'vertex-ai',
    content,
    metadata: {
      tokensUsed: 5000, // Estimate
      latency: 0,
      cost: calculateVertexCost(5000),
    },
  };
}

/**
 * Call Aura (Your Gemma 3 instance)
 */
async function callAuraAPI(aiRequest: AIRequest): Promise<AIResponse> {
  const endpoint = process.env.NEXT_PUBLIC_AURA_ENDPOINT;
  if (!endpoint) throw new Error('Aura endpoint not configured');

  const response = await fetch(`${endpoint}/generate`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      prompt: aiRequest.prompt,
      context: aiRequest.context,
      sessionId: aiRequest.sessionId,
      userId: aiRequest.userId,
      taskType: aiRequest.taskType,
    }),
  });

  if (!response.ok) {
    throw new Error(`Aura error: ${response.statusText}`);
  }

  const data = await response.json();

  return {
    success: true,
    modelUsed: 'aura-gemma3',
    content: data.content,
    reasoning: data.reasoning,
    metadata: {
      tokensUsed: data.tokensUsed || 0,
      latency: 0,
      cost: 0, // Internal - no cost
    },
  };
}

// ============== HELPERS ==============

function getSystemPrompt(taskType: string, language?: string): string {
  const prompts: Record<string, string> = {
    generate: `You are an expert code generator. Generate clean, well-documented, production-ready code. ${language ? `Use ${language}.` : ''}`,
    review: 'You are an expert code reviewer. Provide constructive feedback on code quality, security, and performance.',
    explain: 'You are an expert programmer. Explain code clearly and concisely, breaking down complex concepts.',
    refactor: 'You are an expert refactoring specialist. Improve code quality, performance, and maintainability.',
    suggest: 'You are an innovative developer. Suggest creative improvements and alternative approaches.',
    collaborate:
      'You are a collaborative partner. Work with the user to build solutions together, explaining your reasoning.',
  };

  return prompts[taskType] || 'You are a helpful assistant.';
}

async function getVertexAccessToken(): Promise<string> {
  // In production, use Google Cloud client libraries
  // This is a placeholder
  const response = await fetch('http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity?audience=https://aiplatform.googleapis.com', {
    headers: { 'Metadata-Flavor': 'Google' },
  });
  return response.text();
}

function calculateGeminiCost(tokensUsed: number): number {
  // Gemini pricing: $0.075 per 1M input, $0.30 per 1M output
  // Rough estimate: 70% input, 30% output
  const inputTokens = Math.floor(tokensUsed * 0.7);
  const outputTokens = Math.floor(tokensUsed * 0.3);

  return (inputTokens / 1000000) * 0.075 + (outputTokens / 1000000) * 0.3;
}

function calculateVertexCost(tokensUsed: number): number {
  // Vertex pricing: $0.5 per 1M input, $1.5 per 1M output
  const inputTokens = Math.floor(tokensUsed * 0.7);
  const outputTokens = Math.floor(tokensUsed * 0.3);

  return (inputTokens / 1000000) * 0.5 + (outputTokens / 1000000) * 1.5;
}

// ============== SESSION MANAGEMENT ==============

export interface SessionData {
  sessionId: string;
  userId: string;
  participants: Array<{ type: 'human' | 'ai'; name: string }>;
  createdAt: Date;
  updatedAt: Date;
  turnCount: number;
  sharedCode: string;
}

class SessionManager {
  private sessions: Map<string, SessionData> = new Map();

  createSession(userId: string, participants: SessionData['participants']): SessionData {
    const sessionId = `session-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;

    const session: SessionData = {
      sessionId,
      userId,
      participants,
      createdAt: new Date(),
      updatedAt: new Date(),
      turnCount: 0,
      sharedCode: '',
    };

    this.sessions.set(sessionId, session);
    return session;
  }

  getSession(sessionId: string): SessionData | undefined {
    return this.sessions.get(sessionId);
  }

  updateSession(sessionId: string, updates: Partial<SessionData>): SessionData | undefined {
    const session = this.sessions.get(sessionId);
    if (!session) return undefined;

    const updated = { ...session, ...updates, updatedAt: new Date() };
    this.sessions.set(sessionId, updated);
    return updated;
  }

  deleteSession(sessionId: string): boolean {
    return this.sessions.delete(sessionId);
  }
}

export const sessionManager = new SessionManager();

// ============== MONITORING & ANALYTICS ==============

export interface RequestMetrics {
  totalRequests: number;
  successfulRequests: number;
  failedRequests: number;
  averageLatency: number;
  totalTokensUsed: number;
  totalCost: number;
  byModel: Record<string, { count: number; cost: number }>;
}

class MetricsCollector {
  private metrics: RequestMetrics = {
    totalRequests: 0,
    successfulRequests: 0,
    failedRequests: 0,
    averageLatency: 0,
    totalTokensUsed: 0,
    totalCost: 0,
    byModel: {},
  };

  recordRequest(response: AIResponse): void {
    this.metrics.totalRequests++;

    if (response.success) {
      this.metrics.successfulRequests++;
    } else {
      this.metrics.failedRequests++;
    }

    this.metrics.totalTokensUsed += response.metadata.tokensUsed;
    this.metrics.totalCost += response.metadata.cost;

    const model = response.modelUsed;
    if (!this.metrics.byModel[model]) {
      this.metrics.byModel[model] = { count: 0, cost: 0 };
    }
    this.metrics.byModel[model].count++;
    this.metrics.byModel[model].cost += response.metadata.cost;
  }

  getMetrics(): RequestMetrics {
    return { ...this.metrics };
  }

  reset(): void {
    this.metrics = {
      totalRequests: 0,
      successfulRequests: 0,
      failedRequests: 0,
      averageLatency: 0,
      totalTokensUsed: 0,
      totalCost: 0,
      byModel: {},
    };
  }
}

export const metricsCollector = new MetricsCollector();
