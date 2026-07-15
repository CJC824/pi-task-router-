import {
  createAssistantMessageEventStream,
  type Api,
  type AssistantMessage,
  type Context,
  type Model,
  type SimpleStreamOptions,
} from "@earendil-works/pi-ai";
import { streamSimple } from "@earendil-works/pi-ai/compat";
import {
  DynamicBorder,
  type ExtensionAPI,
  type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { Container, Text } from "@earendil-works/pi-tui";
import { execFile } from "node:child_process";
import { promisify } from "node:util";

const ROUTER_PROVIDER = "task-router";
const ROUTER_MODEL = "auto";
const TARGET_PROVIDER = "weex-prod";
const CLASSIFIER_MODEL = "gpt-5.6-luna";
const CLASSIFIER_TIMEOUT_MS = 15_000;
const GITNEXUS_TIMEOUT_MS = 30_000;
const execFileAsync = promisify(execFile);

type Tier = "low" | "medium" | "high";

const MODEL_CHAINS: Record<Tier, string[]> = {
  low: ["gpt-5.6-luna", "gpt-5.6-terra"],
  medium: ["gpt-5.6-terra", "gpt-5.6-sol"],
  high: ["gpt-5.6-sol", "gpt-5.6-terra"],
};

const THINKING_BY_TIER: Record<Tier, "low" | "medium" | "high"> = {
  low: "low",
  medium: "medium",
  high: "high",
};

interface RoutingDecision {
  tier: Tier;
  model: string;
  estimatedStoryPoints: number;
  needsArchAnalysis: boolean;
  affectedModules: string[];
  reasoning: string;
  timestamp: number;
}

interface PersistedState {
  version: 1;
  enabled: boolean;
  pinnedTier?: Tier;
  lastDecision?: RoutingDecision;
  lastNonRouterModel?: string;
}

type LogReporter = (message: string, data?: unknown) => void;

function log(message: string, data?: unknown) {
  const suffix = data === undefined ? "" : ` ${String(data)}`;
  console.error(`[task-router ${new Date().toISOString().slice(11, 19)}] ${message}${suffix}`);
}

function isTier(value: unknown): value is Tier {
  return value === "low" || value === "medium" || value === "high";
}

function heuristicDecision(text: string, previous?: RoutingDecision): RoutingDecision {
  const prompt = text.toLowerCase();
  const high = [
    "架构", "跨模块", "接口变更", "调用链", "迁移", "安全", "性能", "设计",
    "重构", "调研", "评估", "architecture", "design", "migration", "security",
    "refactor", "root cause", "tradeoff", "trade-off",
  ];
  const low = [
    "文案", "翻译", "总结", "格式化", "改名", "查找", "一句话", "简短",
    "translate", "summarize", "format", "rename", "one line", "briefly",
  ];
  const implementation = ["实现", "修改", "修复", "加测试", "改一下", "implement", "fix", "patch", "test"];

  let tier: Tier = "medium";
  let reasoning = "常规编码任务，使用中档模型。";
  const continuation = ["继续", "接着", "按上面", "基于这个", "刚才", "照做", "continue"];
  if (previous && continuation.some((keyword) => prompt.includes(keyword))) {
    tier = previous.tier;
    reasoning = "检测到对上一轮任务的延续，沿用上一轮档位。";
  } else if (high.some((keyword) => prompt.includes(keyword)) || prompt.length >= 500) {
    tier = "high";
    reasoning = "检测到架构、跨模块或复杂分析任务。";
  } else if (low.some((keyword) => prompt.includes(keyword)) && prompt.length < 180) {
    tier = "low";
    reasoning = "检测到轻量、只读或文本转换任务。";
  } else if (implementation.some((keyword) => prompt.includes(keyword))) {
    reasoning = "检测到范围明确的实现任务。";
  }

  return {
    tier,
    model: MODEL_CHAINS[tier][0],
    estimatedStoryPoints: tier === "high" ? 8 : tier === "medium" ? 5 : 2,
    needsArchAnalysis: tier === "high",
    affectedModules: [],
    reasoning,
    timestamp: Date.now(),
  };
}

function parseClassifierResult(raw: string): Omit<RoutingDecision, "model" | "timestamp"> | null {
  const start = raw.indexOf("{");
  const end = raw.lastIndexOf("}");
  if (start < 0 || end <= start) return null;

  try {
    const value = JSON.parse(raw.slice(start, end + 1)) as Record<string, unknown>;
    if (!isTier(value.complexity)) return null;
    return {
      tier: value.complexity,
      estimatedStoryPoints:
        typeof value.estimatedStoryPoints === "number" && Number.isFinite(value.estimatedStoryPoints)
          ? value.estimatedStoryPoints
          : value.complexity === "high" ? 8 : value.complexity === "medium" ? 5 : 2,
      needsArchAnalysis: value.needsArchAnalysis === true,
      affectedModules: Array.isArray(value.affectedModules)
        ? value.affectedModules.filter((item): item is string => typeof item === "string").slice(0, 10)
        : [],
      reasoning: typeof value.reasoning === "string" ? value.reasoning.slice(0, 500) : "分类器决策。",
    };
  } catch {
    return null;
  }
}

const CLASSIFIER_PROMPT = `你是编码任务复杂度分类器。只输出 JSON：
{"complexity":"low|medium|high","estimatedStoryPoints":number,"needsArchAnalysis":boolean,"affectedModules":string[],"reasoning":string}
low：只读查询、文案、总结、单文件微小改动。
medium：范围明确的普通实现、修复或测试。
high：架构、跨模块、公共接口、调用链、大型重构或高风险改动。`;

async function classifyTask(
  registry: ExtensionContext["modelRegistry"],
  taskText: string,
  images: Array<{ mimeType: string; data: string }>,
  previous: RoutingDecision | undefined,
  signal?: AbortSignal,
  report: LogReporter = log,
  onUsage?: (usage: AssistantMessage["usage"]) => void,
): Promise<RoutingDecision | null> {
  const startedAt = Date.now();
  const model = registry.find(TARGET_PROVIDER, CLASSIFIER_MODEL);
  if (!model) {
    report(`📥 分类原始返回 | 耗时 ${Date.now() - startedAt}ms | 分类模型不存在`);
    return null;
  }

  const auth = await registry.getApiKeyAndHeaders(model);
  if (!auth.ok || !auth.apiKey) {
    report(`📥 分类原始返回 | 耗时 ${Date.now() - startedAt}ms | 分类模型缺少认证`);
    return null;
  }

  const content: Array<
    | { type: "text"; text: string }
    | { type: "image"; mimeType: string; data: string }
  > = [{
    type: "text",
    text: `${CLASSIFIER_PROMPT}\n上一轮档位：${previous?.tier ?? "无"}\n任务：${taskText}`,
  }];
  content.push(...images.map((image) => ({ type: "image" as const, ...image })));

  const timeoutSignal = AbortSignal.timeout(CLASSIFIER_TIMEOUT_MS);
  const requestSignal = signal ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal;
  const context: Context = {
    messages: [{ role: "user", content, timestamp: Date.now() }],
  };

  try {
    let raw = "";
    const response = streamSimple(model, context, {
      apiKey: auth.apiKey,
      headers: auth.headers,
      reasoning: "low",
      signal: requestSignal,
    });
    for await (const event of response) {
      if (event.type === "text_delta") raw += event.delta;
      if (event.type === "done") onUsage?.(event.message.usage);
      if (event.type === "error") {
        onUsage?.(event.error.usage);
        report(`📥 分类原始返回 | 耗时 ${Date.now() - startedAt}ms | ${raw.trim() || "模型返回错误"}`);
        return null;
      }
    }
    report(`📥 分类原始返回 | 耗时 ${Date.now() - startedAt}ms | ${(raw.trim() || "(空)").replace(/\s+/g, " ").slice(0, 2_000)}`);
    const parsed = parseClassifierResult(raw);
    if (!parsed) return null;
    return {
      ...parsed,
      model: MODEL_CHAINS[parsed.tier][0],
      timestamp: Date.now(),
    };
  } catch (error) {
    report(`📥 分类原始返回 | 耗时 ${Date.now() - startedAt}ms | 请求异常`, error);
    return null;
  }
}

async function runGitNexus(cwd: string, taskText: string, modules: string[], report: LogReporter = log): Promise<string | null> {
  const query = [taskText, ...modules].filter(Boolean).join(" ").slice(0, 500);
  if (!query) {
    report("🏗️ GitNexus 跳过 | 原因 无有效查询");
    return null;
  }
  report(`🏗️ GitNexus 开始分析 | 模块数 ${modules.length}`);

  const run = (args: string[]) =>
    execFileAsync("gitnexus", args, { cwd, timeout: GITNEXUS_TIMEOUT_MS, maxBuffer: 200_000 });

  try {
    let stdout: string;
    try {
      ({ stdout } = await run([
        "query", query, "--context", taskText.slice(0, 1_000),
        "--goal", "identify affected execution flows and blast radius", "--limit", "3",
      ]));
    } catch {
      await run(["analyze", "--index-only"]);
      ({ stdout } = await run([
        "query", query, "--context", taskText.slice(0, 1_000),
        "--goal", "identify affected execution flows and blast radius", "--limit", "3",
      ]));
    }

    const result = JSON.parse(stdout) as { processes?: Array<{ summary?: string }> };
    const summaries = (result.processes ?? []).map((item) => item.summary).filter(Boolean);
    report(`🏗️ GitNexus 完成 | 命中 ${summaries.length}`);
    return summaries.length ? `GitNexus blast radius：${summaries.join("；").slice(0, 4_000)}` : null;
  } catch (error) {
    report("🏗️ GitNexus 跳过 | 原因 分析不可用", error);
    return null;
  }
}

function errorMessage(model: Model<Api>, error: unknown): AssistantMessage {
  return {
    role: "assistant",
    content: [],
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: "error",
    errorMessage: error instanceof Error ? error.message : String(error),
    timestamp: Date.now(),
  };
}

export default function taskRouter(pi: ExtensionAPI) {
  let registry: ExtensionContext["modelRegistry"] | undefined;
  let enabled = true;
  let pinnedTier: Tier | undefined;
  let lastDecision: RoutingDecision | undefined;
  let lastNonRouterModel: string | undefined;
  let internalModelSwitch = false;
  let initialized = false;
  let persistedSnapshot = "";
  let loggedDelegationModel: string | undefined;
  let taskActive = false;
  let tokenUsage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: 0 };

  const addTokenUsage = (usage: AssistantMessage["usage"]) => {
    tokenUsage.input += usage.input;
    tokenUsage.output += usage.output;
    tokenUsage.cacheRead += usage.cacheRead;
    tokenUsage.cacheWrite += usage.cacheWrite;
    tokenUsage.totalTokens += usage.totalTokens;
    tokenUsage.cost += usage.cost.total;
  };

  pi.registerEntryRenderer("task-router-log", (entry, _options, theme) => {
    const { message, level } = entry.data as { message: string; level: "info" | "success" | "warning" | "error" };
    const color = level === "error" ? "error" : level === "warning" ? "warning" : level === "success" ? "success" : "accent";
    const card = new Container();
    card.addChild(new DynamicBorder((text: string) => theme.fg(color, text)));
    card.addChild(new Text(
      `${theme.fg(color, theme.bold("task-router"))} ${theme.fg("text", message)}`,
      1,
      0,
      (text) => theme.bg("customMessageBg", text),
    ));
    card.addChild(new DynamicBorder((text: string) => theme.fg(color, text)));
    return card;
  });

  const logCard: LogReporter = (message, data) => {
    log(message, data);
    const level = message.startsWith("❌") || message.startsWith("🔴")
      ? "error"
      : message.startsWith("⚠️")
        ? "warning"
        : message.startsWith("✅") || message.startsWith("🟢")
          ? "success"
          : "info";
    const shouldPersist = /^(✅ 分类完成|⚡ 简单任务|⚠️ 分类失败|✅ 模型响应成功|❌ .*失败|🔴 Router|🏗️ GitNexus|📊 Token 使用)/.test(message);
    if (!shouldPersist) return;
    try {
      pi.appendEntry("task-router-log", {
        message,
        level,
      });
    } catch {
      // Session may already be shutting down.
    }
  };

  const logRouterState = (reason: string) =>
    logCard(`${enabled ? "🟢 Router 开启" : "🔴 Router 关闭"} | pin ${pinnedTier ?? "auto"} | ${reason}`);

  const persist = () => {
    const state: PersistedState = {
      version: 1,
      enabled,
      pinnedTier,
      lastDecision,
      lastNonRouterModel,
    };
    const snapshot = JSON.stringify(state);
    if (snapshot === persistedSnapshot) return;
    try {
      pi.appendEntry("task-router-state", state);
      persistedSnapshot = snapshot;
    } catch {
      // Session may already be shutting down.
    }
  };

  const setModel = async (model: Model<Api>) => {
    internalModelSwitch = true;
    try {
      return await pi.setModel(model);
    } finally {
      internalModelSwitch = false;
    }
  };

  const switchToRouter = async (ctx: ExtensionContext) => {
    const routerModel = ctx.modelRegistry.find(ROUTER_PROVIDER, ROUTER_MODEL);
    if (!routerModel) {
      logCard(`🔴 Router 切换失败 | pin ${pinnedTier ?? "auto"} | 找不到 task-router/auto`);
      return false;
    }
    if (ctx.model?.provider !== ROUTER_PROVIDER) {
      lastNonRouterModel = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : lastNonRouterModel;
    }
    const ok = await setModel(routerModel);
    if (ok) {
      enabled = true;
      logRouterState("已切换到 task-router/auto");
    } else {
      logCard(`🔴 Router 切换失败 | pin ${pinnedTier ?? "auto"} | task-router/auto 不可用`);
    }
    return ok;
  };

  pi.registerProvider(ROUTER_PROVIDER, {
    name: "Task Router",
    baseUrl: "router://local",
    apiKey: "task-router",
    api: "task-router-local",
    models: [{
      id: ROUTER_MODEL,
      name: "Task Router Auto",
      reasoning: true,
      thinkingLevelMap: { xhigh: "xhigh", max: "max" },
      input: ["text", "image"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 1_050_000,
      maxTokens: 16_384,
    }],
    streamSimple(routerModel, context, options) {
      const output = createAssistantMessageEventStream();

      (async () => {
        try {
          if (!registry) throw new Error("Task router 尚未完成初始化");
          const decision = lastDecision ?? heuristicDecision("", undefined);
          const candidates = MODEL_CHAINS[decision.tier];
          let lastError: unknown;

          for (const modelId of candidates) {
            const targetRef = `${TARGET_PROVIDER}/${modelId}`;
            const modelRole = modelId === candidates[0] ? "主模型" : "备用模型";
            if (loggedDelegationModel !== targetRef) {
              logCard(`🚚 开始委派真实模型 | 模型 ${targetRef} | ${modelRole}`);
            }

            const target = registry.find(TARGET_PROVIDER, modelId);
            if (!target) {
              lastError = new Error(`找不到路由目标 ${targetRef}`);
              logCard(`❌ ${modelRole}失败 | 模型 ${targetRef} | 原因 ${lastError.message}`);
              continue;
            }
            const auth = await registry.getApiKeyAndHeaders(target);
            if (!auth.ok || !auth.apiKey) {
              lastError = new Error(`路由目标 ${targetRef} 缺少认证`);
              logCard(`❌ ${modelRole}失败 | 模型 ${targetRef} | 原因 ${lastError.message}`);
              continue;
            }

            try {
              logCard(`📚 转发上下文 | 模型 ${targetRef} | messages ${context.messages.length}`);
              const { apiKey: _routerKey, headers: _routerHeaders, reasoning: _routerReasoning, ...forward } = options ?? {};
              const delegated = streamSimple(target, context, {
                ...forward,
                apiKey: auth.apiKey,
                headers: auth.headers,
                reasoning: THINKING_BY_TIER[decision.tier],
              } as SimpleStreamOptions);
              const buffered: any[] = [];
              let contentStarted = false;
              let failedBeforeContent = false;
              let failedAfterContent = false;

              for await (const event of delegated) {
                if (event.type === "done") addTokenUsage(event.message.usage);
                if (event.type === "error") {
                  addTokenUsage(event.error.usage);
                  lastError = new Error(event.error.errorMessage ?? `模型 ${modelId} 请求失败`);
                  if (!contentStarted) {
                    failedBeforeContent = true;
                    break;
                  }
                  failedAfterContent = true;
                }
                if (!contentStarted) {
                  buffered.push(event);
                  if (["text_delta", "thinking_delta", "toolcall_delta", "toolcall_end", "done"].includes(event.type)) {
                    contentStarted = true;
                    for (const pending of buffered) output.push(pending);
                    buffered.length = 0;
                  }
                } else {
                  output.push(event);
                }
              }

              if (failedBeforeContent) {
                logCard(`❌ ${modelRole}失败 | 模型 ${targetRef} | 原因 ${lastError instanceof Error ? lastError.message : String(lastError)}`);
                continue;
              }
              for (const pending of buffered) output.push(pending);
              if (failedAfterContent) {
                logCard(`❌ 模型响应失败 | 模型 ${targetRef} | 原因 输出已开始，无法安全回退`);
                output.end();
                return;
              }
              if (modelId !== decision.model) {
                lastDecision = { ...decision, model: modelId, reasoning: `${decision.reasoning}；主模型失败，已自动回退。` };
                persist();
              }
              if (loggedDelegationModel !== targetRef) {
                logCard(
                  `✅ 模型响应成功 | 已选择模型 ${targetRef} | tier ${decision.tier} | thinking ${THINKING_BY_TIER[decision.tier]}`
                  + (decision.needsArchAnalysis ? "" : " | GitNexus 跳过 | 原因 needsArch=false"),
                );
                loggedDelegationModel = targetRef;
              }
              output.end();
              return;
            } catch (error) {
              lastError = error;
              logCard(`❌ ${modelRole}失败 | 模型 ${targetRef} | 原因 ${error instanceof Error ? error.message : String(error)}`);
            }
          }

          throw lastError ?? new Error("没有可用的路由目标模型");
        } catch (error) {
          output.push({ type: "error", reason: "error", error: errorMessage(routerModel, error) });
          output.end();
        }
      })();

      return output;
    },
  });

  pi.registerCommand("router", {
    description: "任务模型路由：on/off/status/pin <high|medium|low|auto>",
    handler: async (args, ctx) => {
      const [command = "status", value] = (args ?? "").trim().toLowerCase().split(/\s+/);
      const requestedTier = isTier(command) ? command : isTier(value) ? value : undefined;

      if (command === "off") {
        enabled = false;
        const targetRef = lastNonRouterModel ?? (lastDecision ? `${TARGET_PROVIDER}/${lastDecision.model}` : undefined);
        if (targetRef) {
          const slash = targetRef.indexOf("/");
          const model = ctx.modelRegistry.find(targetRef.slice(0, slash), targetRef.slice(slash + 1));
          if (model) await setModel(model);
        }
        logRouterState("命令 /router off");
      } else if (command === "on") {
        await switchToRouter(ctx);
      } else if (command === "auto" || (command === "pin" && value === "auto")) {
        pinnedTier = undefined;
        await switchToRouter(ctx);
      } else if (requestedTier) {
        pinnedTier = requestedTier;
        await switchToRouter(ctx);
      } else if (command !== "status") {
        ctx.ui.notify("用法：/router on|off|status|pin high|medium|low|auto", "warning");
        return;
      }

      persist();
      const route = lastDecision ? `${lastDecision.tier}/${lastDecision.model}` : "尚未决策";
      ctx.ui.notify(
        `自动路由：${enabled ? "开启" : "关闭"}；固定档：${pinnedTier ?? "auto"}；当前：${route}`,
        "info",
      );
    },
  });

  pi.on("session_start", async (_event, ctx) => {
    registry = ctx.modelRegistry;
    const saved = (ctx.sessionManager.getBranch() as Array<any>)
      .filter((entry) => entry.type === "custom" && entry.customType === "task-router-state")
      .map((entry) => entry.data as PersistedState)
      .findLast((state) => state?.version === 1);

    if (saved) {
      enabled = saved.enabled;
      pinnedTier = isTier(saved.pinnedTier) ? saved.pinnedTier : undefined;
      lastDecision = isTier(saved.lastDecision?.tier) ? saved.lastDecision : undefined;
      lastNonRouterModel = saved.lastNonRouterModel;
      persistedSnapshot = JSON.stringify(saved);
    }
    initialized = true;

    if (enabled && ctx.model?.provider !== ROUTER_PROVIDER) {
      await switchToRouter(ctx);
    } else {
      logRouterState(`会话启动 | 当前模型 ${ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "无"}`);
    }
    const route = lastDecision ? `${lastDecision.tier} → ${lastDecision.model}` : "auto";
    ctx.ui.setStatus("task-router", `router:${route}`);
  });

  pi.on("model_select", (event, ctx) => {
    registry = ctx.modelRegistry;
    if (!initialized || internalModelSwitch) return;
    if (event.model.provider === ROUTER_PROVIDER) {
      enabled = true;
    } else {
      enabled = false;
      lastNonRouterModel = `${event.model.provider}/${event.model.id}`;
      ctx.ui.setStatus("task-router", undefined);
    }
    logRouterState(`模型选择 | ${event.model.provider}/${event.model.id} | ${event.source}`);
    persist();
  });

  pi.on("before_agent_start", async (event, ctx) => {
    logCard("🔔 before_agent_start 已触发");
    registry = ctx.modelRegistry;
    const taskText = event.prompt.trim();
    if (!enabled || ctx.model?.provider !== ROUTER_PROVIDER || !taskText) return;

    const images = (event.images ?? []).map((image) => ({ mimeType: image.mimeType, data: image.data }));
    loggedDelegationModel = undefined;
    taskActive = true;
    tokenUsage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: 0 };
    logCard(`🚀 开始分类 | 任务预览 ${taskText.replace(/\s+/g, " ").slice(0, 120)} | 图片数 ${images.length}`);
    const localDecision = heuristicDecision(taskText, lastDecision);
    const skipClassifier = localDecision.tier === "low" && images.length === 0;
    const classified = skipClassifier ? null : await classifyTask(
      ctx.modelRegistry,
      taskText,
      images,
      lastDecision,
      ctx.signal,
      logCard,
      addTokenUsage,
    );
    let decision = classified ?? localDecision;
    if (skipClassifier) {
      logCard(`⚡ 简单任务，跳过分类模型 | 使用本地规则 | tier ${decision.tier} | storyPoints ${decision.estimatedStoryPoints}`);
    } else if (classified) {
      logCard(`✅ 分类完成 | tier ${decision.tier} | storyPoints ${decision.estimatedStoryPoints} | needsArch ${decision.needsArchAnalysis}`);
    } else {
      logCard(`⚠️ 分类失败，使用本地规则 | tier ${decision.tier}`);
    }

    if (pinnedTier) {
      decision = {
        ...decision,
        tier: pinnedTier,
        model: MODEL_CHAINS[pinnedTier][0],
        needsArchAnalysis: pinnedTier === "high" || decision.needsArchAnalysis,
        reasoning: `用户固定为 ${pinnedTier} 档。`,
      };
    }

    logCard(`🧭 路由决策 | 选择模型 ${TARGET_PROVIDER}/${decision.model} | tier ${decision.tier} | points ${decision.estimatedStoryPoints} | 依据 ${decision.reasoning}`);
    lastDecision = decision;
    persist();
    ctx.ui.setStatus("task-router", `router:${decision.tier} → ${decision.model}`);
    ctx.ui.notify(
      `任务已自动路由 → ${decision.model} (${decision.tier}, 预估 ${decision.estimatedStoryPoints} points)\n依据: ${decision.reasoning}`,
      "info",
    );

    if (decision.needsArchAnalysis) {
      const analysis = await runGitNexus(ctx.cwd, taskText, decision.affectedModules, logCard);
      if (analysis) {
        return {
          message: {
            customType: "task-router-analysis",
            content: `[架构影响分析]\n${analysis}`,
            display: true,
          },
        };
      }
    }
  });

  pi.on("agent_settled", () => {
    if (!taskActive) return;
    taskActive = false;
    logCard(
      `📊 Token 使用 | 输入 ${tokenUsage.input.toLocaleString()} | 输出 ${tokenUsage.output.toLocaleString()} | `
      + `缓存读取 ${tokenUsage.cacheRead.toLocaleString()} | 缓存写入 ${tokenUsage.cacheWrite.toLocaleString()} | `
      + `总计 ${tokenUsage.totalTokens.toLocaleString()} | 费用 $${tokenUsage.cost.toFixed(6)}`,
    );
  });

  log("已加载逻辑 Provider：task-router/auto");
}
