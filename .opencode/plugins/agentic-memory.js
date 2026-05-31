/**
 * agentic-memory-mcp OpenCode Plugin
 *
 * Companion plugin that enhances the agentic-memory MCP server integration
 * with runtime logging, session awareness, and TUI notifications.
 */

export const AgenticMemoryPlugin = async ({ client }) => {
  let memoryOpsCount = 0

  const MEMORY_TOOLS = [
    "memory_node_add",
    "memory_node_get",
    "memory_node_update",
    "memory_node_delete",
    "memory_edge_add",
    "memory_retrieve",
    "memory_corroborate",
    "memory_stats",
    "memory_prune",
  ]

  const log = (level, message, extra = {}) => {
    client.app.log({
      body: {
        service: "agentic-memory",
        level,
        message,
        ...extra,
      },
    })
  }

  return {
    /** Track memory tool usage */
    "tool.execute.after": async (input, output) => {
      if (MEMORY_TOOLS.includes(input.tool)) {
        memoryOpsCount++
        log("debug", `Memory tool executed: ${input.tool}`, {
          tool: input.tool,
          args: input.args,
          opsCount: memoryOpsCount,
        })
      }
    },

    /** Show a toast when memory tools are used (TUI only) */
    "tui.toast.show": async (input) => {
      if (input.tool && MEMORY_TOOLS.includes(input.tool)) {
        return {
          title: "Agentic Memory",
          description: `${input.tool.replace("memory_", "").replaceAll("_", " ")}`,
          variant: "info",
        }
      }
    },

    /** Log when a session is created */
    "session.created": async (input) => {
      memoryOpsCount = 0
      log("info", "Session started — memory tools available", {
        tools: MEMORY_TOOLS,
      })
    },

    /** Log session stats on idle */
    "session.idle": async (input) => {
      if (memoryOpsCount > 0) {
        log("info", `Session finished with ${memoryOpsCount} memory operation(s)`)
      }
    },
  }
}
