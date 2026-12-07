# Session 13 — the LangGraph estimation flow of estimador-cag. Thin: the service IA
# owns the graph and its checkpoint; this controller starts runs, shows the snapshot
# and feeds the reviewer's decision to the single human gate.
module Rag
  class GraphEstimationRunsController < ApplicationController
    before_action :set_run, only: %i[show resume refresh]

    def index
      @runs = GraphEstimationRun.recent.limit(30)
    end

    def new
      @run = GraphEstimationRun.new
    end

    def create
      @run = GraphEstimationRun.new(
        transcript: params.dig(:graph_estimation_run, :transcript).to_s.strip,
        estimation_id: SecureRandom.uuid
      )
      return render :new, status: :unprocessable_entity unless @run.save

      with_service_errors do
        @run.apply_run_state!(client.graph_start(transcript: @run.transcript, estimation_id: @run.estimation_id))
        redirect_to rag_graph_estimation_run_path(@run)
      end
    end

    def show
    end

    def refresh
      with_service_errors do
        @run.apply_run_state!(client.graph_state(estimation_id: @run.estimation_id))
        redirect_to rag_graph_estimation_run_path(@run), notice: "Estado actualizado desde el checkpoint."
      end
    end

    def resume
      unless @run.paused?
        return redirect_to rag_graph_estimation_run_path(@run), alert: "No hay una revisión pendiente."
      end

      decision = {
        validated: params[:decision] == "validate",
        estimate_overrides: edited_components,
        comment: params[:comment].to_s.strip.presence
      }
      with_service_errors do
        @run.apply_run_state!(client.graph_resume(estimation_id: @run.estimation_id, decision: decision))
        redirect_to rag_graph_estimation_run_path(@run)
      end
    rescue ArgumentError
      redirect_to rag_graph_estimation_run_path(@run), alert: "Los días deben ser enteros no negativos."
    end

    private

    def set_run
      @run = GraphEstimationRun.find(params[:id])
    end

    def client
      EstimatorAi::RagEstimateClient.new
    end

    # Only the components whose days the reviewer changed produce an override; the
    # service re-derives total_engineer_days from them.
    def edited_components
      edited = params[:components]
      return nil if edited.blank? || @run.estimate_components.empty?

      changed = false
      components = @run.estimate_components.each_with_index.map do |component, index|
        raw = edited.dig(index.to_s, :engineer_days)
        next component if raw.nil?

        raw = raw.to_s.strip
        days = raw.empty? ? nil : Integer(raw, 10)
        raise ArgumentError if days&.negative?

        changed ||= days != component["engineer_days"]
        component.merge("engineer_days" => days)
      end
      changed ? { "components" => components } : nil
    end

    def with_service_errors
      yield
    rescue EstimatorAi::Error, Faraday::Error => e
      Rails.logger.warn("graph_request_failed error_type=#{e.class}")
      redirect_to rag_graph_estimation_run_path(@run), alert: "No se pudo completar la operación: #{e.message}"
    end
  end
end
