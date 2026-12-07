module Rag
  class SupervisorEstimationRun < ApplicationRecord
    self.table_name = "supervisor_estimation_runs"

    validates :transcript, presence: true, length: { minimum: 100, maximum: 50_000 }
    validates :estimation_id, presence: true, uniqueness: true

    scope :awaiting_review, -> { where(run_state: "paused", status: "awaiting_human_review").order(:created_at) }
    scope :recent, -> { order(created_at: :desc) }

    def apply_run_state!(response)
      state = response.fetch("state")
      status = response.fetch("status")
      unless %w[paused completed].include?(state)
        raise EstimatorAi::ServerError, "Estado de ejecución desconocido: #{state}"
      end
      update!(run_state: state, status: status, payload: response)
    rescue KeyError
      raise EstimatorAi::ServerError, "La respuesta del supervisor no contiene estado o status."
    end

    def pending_review? = run_state == "paused" && status == "awaiting_human_review"
    def estimate = payload["estimate"] || {}
    def estimate_components = Array(estimate["components"])
    def review = payload["pending_review"] || {}
  end
end
