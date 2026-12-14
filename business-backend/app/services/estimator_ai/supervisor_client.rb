module EstimatorAi
  class SupervisorClient < EstimateKeyClient
    def start(transcript:, estimation_id:)
      post_json("/v1/estimate/supervisor", { transcript: transcript, estimation_id: estimation_id })
    end

    def state(estimation_id:)
      get_json("/v1/estimate/supervisor/#{estimation_id}/state")
    end

    def resume(estimation_id:, decision:, note: nil, estimate_overrides: nil)
      body = { decision: decision, note: note, estimate_overrides: estimate_overrides }.compact
      post_json("/v1/estimate/supervisor/#{estimation_id}/resume", body)
    end
  end
end
