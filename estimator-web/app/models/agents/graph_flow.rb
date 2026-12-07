# Read-only, didactic catalog of the S13 LangGraph estimation flow as built in
# estimador-cag (`app/graph/build.py`). Single source of truth for the "Agentes
# del grafo" section of the Agentes console and for `agents/graph_flow`.
#
# Deliberately static: the service IA is not consulted, so the screens render
# even when it is down. Models are the `.env` defaults in `app/config.py`; the
# knob names are shown as documentation, not as editable fields.
module Agents
  class GraphFlow
    # - kind: :agent | :gate | :fanout | :check (drives the badge + styling)
    # - edge: transition that LEAVES this node
    #         :edge (static) | :send (Send fan-out) | :join (fan-in) | :conditional | :end
    Node = Struct.new(
      :key, :label, :node_fn, :kind, :model, :config_key, :role, :explanation, :edge,
      keyword_init: true
    )

    NODES = [
      Node.new(
        key: "extract",
        label: "Extract requirements",
        node_fn: "extract_requirements",
        kind: :agent,
        model: "gpt-4o-mini",
        config_key: "GRAPH_EXTRACTION_MODEL",
        role: "Extrae los requisitos de la transcripción.",
        explanation: "Lee la transcripción y devuelve la lista de requisitos funcionales y no " \
                     "funcionales. Con reintentos (GRAPH_RETRY_*) y timeout por nodo; si falla, " \
                     "reintenta con FALLBACK_MODEL y, en último caso, un fallback determinista.",
        edge: :edge
      ),
      Node.new(
        key: "classify",
        label: "Classify components",
        node_fn: "classify_components",
        kind: :agent,
        model: "gpt-4o-mini",
        config_key: "GRAPH_EXTRACTION_MODEL",
        role: "Agrupa los requisitos en componentes estimables.",
        explanation: "Convierte los requisitos en componentes (nombre + descripción). Cada " \
                     "componente se busca después en los presupuestos históricos.",
        edge: :send
      ),
      Node.new(
        key: "search",
        label: "Search component ×N",
        node_fn: "search_component",
        kind: :fanout,
        model: nil,
        config_key: "GRAPH_SEARCH_PARALLEL / GRAPH_SEARCH_MAX_CONCURRENCY",
        role: "Busca referencias históricas para cada componente.",
        explanation: "Sin LLM: fan-out con la Send API, una rama por componente contra la BBDD " \
                     "vectorial de presupuestos. Con GRAPH_SEARCH_PARALLEL=false se usa un único " \
                     "nodo secuencial search_budgets. Los resultados se acumulan en budget_matches " \
                     "mediante un reducer.",
        edge: :join
      ),
      Node.new(
        key: "generate",
        label: "Generate estimate",
        node_fn: "generate_estimate",
        kind: :agent,
        model: "gpt-4o",
        config_key: "GRAPH_GENERATION_MODEL",
        role: "Redacta la estimación en días de ingeniería por componente.",
        explanation: "Recibe requisitos, componentes y referencias y produce la estimación " \
                     "consolidada (componentes con engineer_days y justificación, más el total).",
        edge: :edge
      ),
      Node.new(
        key: "validate",
        label: "Validate & consolidate",
        node_fn: "validate_and_consolidate",
        kind: :check,
        model: nil,
        config_key: nil,
        role: "Guardarraíles deterministas: fija validated o needs_review.",
        explanation: "Comprueba que cada componente tenga referencias y caiga en [0,5×min, 2×max] " \
                     "de ellas, y que el total cuadre con la suma. Cada incidencia se acumula en " \
                     "errors.",
        edge: :conditional
      ),
      Node.new(
        key: "human_review",
        label: "🧑 Gate · revisión humana",
        node_fn: "human_review",
        kind: :gate,
        model: nil,
        config_key: "GRAPH_HITL_ENABLED",
        role: "Pausa las estimaciones needs_review para validación humana.",
        explanation: "interrupt() persiste el estado en el checkpoint de Postgres y expone la " \
                     "estimación, sus incidencias y las referencias. Al reanudar con " \
                     "{validated, estimate_overrides, comment} aplica los cambios, recalcula el " \
                     "total y vuelve a pasar los guardarraíles para dejar constancia.",
        edge: :end
      )
    ].freeze

    KIND_LABELS = {
      agent: "agente",
      gate: "gate humano",
      fanout: "fan-out",
      check: "validación"
    }.freeze

    def self.kind_label(kind) = KIND_LABELS.fetch(kind, kind.to_s)

    # Matrix cast (didactic). ``persona`` is the framing sent by the RAG wizard to
    # POST /v1/estimate/agent/{structure,hours}: Neo drafts the structure and
    # Trinity recovers the doubtful hours. It always ends with a guardrail so the
    # character never breaks the required output shape.
    Character = Struct.new(:name, :tagline, :avatar, :classes, :persona, keyword_init: true)

    _guardrail = " Stay fully professional, accurate and concise; never sacrifice " \
                 "correctness or the required output structure for the character."

    CHARACTERS = {
      "extract" => Character.new(
        name: "Morpheus", tagline: "Te mostraré hasta dónde llega la madriguera", avatar: "🕶",
        classes: "bg-emerald-500/20 text-emerald-300 border-emerald-400/40"
      ),
      "classify" => Character.new(
        name: "Niobe", tagline: "Trazo la ruta antes de despegar", avatar: "🧭",
        classes: "bg-teal-500/20 text-teal-300 border-teal-400/40"
      ),
      "search" => Character.new(
        name: "Tank", tagline: "Cargo los programas que hagan falta, en paralelo", avatar: "🎛",
        classes: "bg-sky-500/20 text-sky-300 border-sky-400/40"
      ),
      "generate" => Character.new(
        name: "El Arquitecto", tagline: "Compongo el constructo final", avatar: "📐",
        classes: "bg-cyan-500/20 text-cyan-300 border-cyan-400/40"
      ),
      "validate" => Character.new(
        name: "El Oráculo", tagline: "Te diré la verdad, aunque no guste", avatar: "🔮",
        classes: "bg-violet-500/20 text-violet-300 border-violet-400/40"
      ),
      "human_review" => Character.new(
        name: "El Operador", tagline: "Tú tomas la decisión", avatar: "🧑",
        classes: "bg-white/10 text-white/70 border-white/20"
      ),
      # Wizard agents (not graph nodes): the personas sent to the agent endpoints.
      "structure" => Character.new(
        name: "Neo", tagline: "Yo sé kung-fu — veo la estructura", avatar: "🥋",
        classes: "bg-amber-500/20 text-amber-300 border-amber-400/40",
        persona: "You are Neo: you see the underlying structure of the system with total " \
                 "clarity. Decompose the brief into its true modules and tasks." + _guardrail
      ),
      "recover" => Character.new(
        name: "Trinity", tagline: "Rescato lo que se dio por perdido", avatar: "🏍",
        classes: "bg-fuchsia-500/20 text-fuchsia-300 border-fuchsia-400/40",
        persona: "You are Trinity: decisive and resourceful, you rescue what the first pass " \
                 "missed. Recover the doubtful task-hour estimates with care." + _guardrail
      )
    }.freeze

    def self.character_for(key) = CHARACTERS[key]
  end
end
