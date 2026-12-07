import type { ExtensionAPI } from "@earendil-works/pi-coding-agent"
import type { Model } from "@earendil-works/pi-ai"
import type { Provider } from "@earendil-works/pi-ai/models"
import { openAICompletionsApi } from "@earendil-works/pi-ai/compat"
import { execFile } from "node:child_process"
import { fileURLToPath } from "node:url"
import { promisify } from "node:util"

const providerId = "mlx-agent"
const localApiKey = "mlx-agent-local"
const runtimeRoot = fileURLToPath(new URL("../", import.meta.url))

type Served = {
  id: string
  runtime: string
  contextWindow?: number
  vision?: boolean
  settings: { baseURL: string; apiKey?: string }
}
type ChatModel = Model<"openai-completions">

function isServed(value: unknown): value is Served {
  const row = value as Served | null
  const endpoint = typeof row?.settings?.baseURL === "string"
    ? /^http:\/\/127\.0\.0\.1:([1-9]\d{0,4})\/v1$/.exec(row.settings.baseURL)
    : null
  return typeof row?.id === "string" && row.id.length > 0 && typeof row.runtime === "string"
    && endpoint !== null && Number(endpoint[1]) <= 65535
    && (row.settings.apiKey === undefined ||
        (typeof row.settings.apiKey === "string" && /^[\x21-\x7e]{1,512}$/.test(row.settings.apiKey)))
}

async function discover(): Promise<Served[]> {
  try {
    const { stdout } = await promisify(execFile)("python3", ["-m", "mlx_agent.opencode_provider"], {
      cwd: runtimeRoot,
      env: { ...process.env, PYTHONPATH: runtimeRoot },
      timeout: 15_000,
      maxBuffer: 1024 * 1024,
      encoding: "utf8",
    })
    const models = JSON.parse(stdout)?.models
    return Array.isArray(models) ? models.filter(isServed) : []
  } catch {
    return []
  }
}

export default async function (pi: ExtensionAPI) {
  const routes = new Map((await discover()).map((row) => [row.id, row]))
  const models: ChatModel[] = [...routes.values()].map((row): ChatModel => {
    const reportedContext = row.contextWindow
    const contextWindow = typeof reportedContext === "number" && Number.isSafeInteger(reportedContext)
      && reportedContext > 0 ? reportedContext : 8192
    return {
      id: row.id,
      name: row.id,
      provider: providerId,
      api: "openai-completions",
      baseUrl: row.settings.baseURL,
      reasoning: false,
      input: row.runtime === "mlx-vlm" || row.vision === true ? ["text", "image"] : ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow,
      maxTokens: Math.min(2048, contextWindow),
      compat: { supportsStore: false, supportsStrictMode: false, maxTokensField: "max_tokens" },
    }
  })
  const transport = openAICompletionsApi()
  const route = (model: ChatModel) => {
    const entry = routes.get(model.id)
    if (!entry) throw new Error("MLX Agent model is no longer available. Reload Pi's provider catalog.")
    return { model: { ...model, baseUrl: entry.settings.baseURL }, apiKey: entry.settings.apiKey ?? localApiKey }
  }
  const provider: Provider<"openai-completions"> = {
    id: providerId,
    name: "MLX Agent",
    auth: {
      apiKey: {
        name: "MLX Agent local discovery",
        check: async () => models.length ? { type: "api_key", source: "MLX Agent" } : undefined,
        resolve: async () => models.length ? { auth: { apiKey: localApiKey }, source: "MLX Agent" } : undefined,
      },
    },
    getModels: () => models,
    stream(model, context, options) {
      const target = route(model)
      return transport.stream(target.model, context, { ...options, apiKey: target.apiKey })
    },
    streamSimple(model, context, options) {
      const target = route(model)
      return transport.streamSimple(target.model, context, { ...options, apiKey: target.apiKey })
    },
  }
  pi.registerProvider(provider)
}
