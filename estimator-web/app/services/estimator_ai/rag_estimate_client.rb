module EstimatorAi
  # RAG wizard (S09-S12) and S13 graph endpoints, as exposed by estimador-cag.
  class RagEstimateClient < EstimateKeyClient
    def reformulate(transcript:)
      post_json("/v1/estimate/stages/reformulate", { transcript: transcript })
    end

    # ``config`` carries an agent profile's overrides (model, reasoning_effort,
    # max_iterations); blank values are dropped so the service defaults apply.
    def agent_generate_structure(query:, config: {}, persona: nil)
      post_json("/v1/estimate/agent/structure", { query: query, persona: persona }.merge(config || {}).compact)
    end

    def agent_estimate_task_hours(modules:, config: {}, persona: nil)
      post_json("/v1/estimate/agent/hours", { modules: modules, persona: persona }.merge(config || {}).compact)
    end

    def graph_start(transcript:, estimation_id:)
      post_json("/v1/estimate/graph", { transcript: transcript, estimation_id: estimation_id })
    end

    # ``decision`` is { validated:, estimate_overrides:, comment: } (GraphResumeRequest).
    def graph_resume(estimation_id:, decision:)
      post_json("/v1/estimate/graph/#{estimation_id}/resume", decision.compact)
    end

    def graph_state(estimation_id:)
      get_json("/v1/estimate/graph/#{estimation_id}/state")
    end
  end
end
