// Deterministic "agent" for search/compaction harnesses: runs a configured program
// in the trial workspace and returns its stdout as the trajectory output.
import { randomUUID } from "node:crypto";
import { spawn } from "node:child_process";
import { computeMetrics } from "@microsoft/vally";

function parseConfig(config) {
  if (config === null || typeof config !== "object" || Array.isArray(config)) {
    throw new Error("process executor: defaults.executor.config must be an object");
  }
  const { program, args = [], timeout_ms = 300000, env = {} } = config;
  if (typeof program !== "string" || program.length === 0) {
    throw new Error("process executor: config.program must be a non-empty string");
  }
  if (!Array.isArray(args) || !args.every((a) => typeof a === "string")) {
    throw new Error("process executor: config.args must be a string array");
  }
  if (!Number.isInteger(timeout_ms) || timeout_ms <= 0) {
    throw new Error("process executor: config.timeout_ms must be a positive integer");
  }
  if (env === null || typeof env !== "object" || !Object.values(env).every((v) => typeof v === "string")) {
    throw new Error("process executor: config.env must map names to strings");
  }
  return { program, args, timeout_ms, env };
}

function run(cfg, cwd, extraEnv) {
  return new Promise((resolve) => {
    const child = spawn(cfg.program, cfg.args, {
      cwd,
      env: { ...process.env, ...extraEnv, ...cfg.env },
      windowsHide: true,
    });
    let stdout = "";
    let stderr = "";
    let timedOut = false;
    const timer = setTimeout(() => { timedOut = true; child.kill(); }, cfg.timeout_ms);
    child.stdout.on("data", (d) => { stdout += d; });
    child.stderr.on("data", (d) => { stderr += d; });
    child.on("error", (err) => { clearTimeout(timer); resolve({ code: -1, stdout, stderr: stderr + String(err), timedOut }); });
    child.on("close", (code) => { clearTimeout(timer); resolve({ code, stdout, stderr, timedOut }); });
  });
}

export class ProcessExecutor {
  name = "process";
  supportsEnvVars = true;

  validateConfig(config) { parseConfig(config); }

  async execute(stimulus, options) {
    const cfg = parseConfig(options.executorConfig);
    const startedAt = new Date();
    const res = await run(cfg, options.workDir, options.env ?? {});
    const completedAt = new Date();
    const events = [];
    const metrics = computeMetrics(events);
    metrics.wallTimeMs = completedAt.getTime() - startedAt.getTime();
    const sessionID = randomUUID();
    const output = res.code === 0
      ? res.stdout
      : `process exited ${res.code}${res.timedOut ? " (timeout)" : ""}\n${res.stderr}`;
    return {
      id: sessionID,
      stimulus,
      events,
      metrics,
      output,
      workDir: options.workDir,
      endReason: res.timedOut ? "agent_timeout" : "completed",
      metadata: {
        model: options.model ?? "deterministic",
        skillsLoaded: [],
        startedAt,
        completedAt,
        executor: this.name,
        sessionID,
      },
    };
  }

  async shutdown() {}
}

export function registerExecutors(registry) {
  registry.register(new ProcessExecutor());
}
