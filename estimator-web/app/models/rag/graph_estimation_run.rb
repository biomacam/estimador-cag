# S13 graph run as exposed by estimador-cag: POST /v1/estimate/graph runs to the
# end or pauses at the single "validation_review" gate (GRAPH_HITL_ENABLED); the
# whole response is stored in ``payload`` so the view cannot drift from it.
module Rag
  class GraphEstimationRun < ApplicationRecord
    self.table_name = "graph_estimation_runs"

    STATES = %w[paused completed].freeze

    validates :transcript, presence: true, length: { minimum: 100, maximum: 50_000 }
    validates :estimation_id, presence: true, uniqueness: true

    scope :recent, -> { order(created_at: :desc) }

    def apply_run_state!(response)
      state = response.fetch("state")
      raise EstimatorAi::ServerError, "Estado de ejecución desconocido: #{state}" unless STATES.include?(state)

      update!(graph_state: state, status: response["status"], payload: response)
    rescue KeyError
      raise EstimatorAi::ServerError, "La respuesta del grafo no contiene estado."
    end

    def paused? = graph_state == "paused"
    def completed? = graph_state == "completed"
    def pending_gate = payload["pending_gate"] || {}
    def gate_payload = pending_gate["payload"] || {}
    def estimate = payload["estimate"] || {}
    def estimate_components = Array(estimate["components"])
    def issues = paused? ? Array(gate_payload["issues"]).presence || errors_list : errors_list
    def errors_list = Array(payload["errors"])
    def budget_matches = Array(payload["budget_matches"])
    def requirements = Array(payload["requirements"])
    def review_decision = payload["review_decision"]
  end
end
