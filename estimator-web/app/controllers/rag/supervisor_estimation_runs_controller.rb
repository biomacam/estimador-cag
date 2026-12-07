module Rag
  class SupervisorEstimationRunsController < ApplicationController
    before_action :set_run, only: %i[show resume refresh]

    def index
      @awaiting = SupervisorEstimationRun.awaiting_review.limit(50)
      @recent = SupervisorEstimationRun.recent.limit(20)
    end

    def new
      @run = SupervisorEstimationRun.new
    end

    def create
      @run = SupervisorEstimationRun.new(
        transcript: params.dig(:supervisor_estimation_run, :transcript).to_s.strip,
        estimation_id: SecureRandom.uuid
      )
      return render :new, status: :unprocessable_entity unless @run.save

      with_service_errors do
        @run.apply_run_state!(client.start(transcript: @run.transcript, estimation_id: @run.estimation_id))
        redirect_to rag_supervisor_estimation_run_path(@run)
      end
    end

    def show
    end

    def refresh
      with_service_errors do
        @run.apply_run_state!(client.state(estimation_id: @run.estimation_id))
        redirect_to rag_supervisor_estimation_run_path(@run), notice: "Estado actualizado."
      end
    end

    def resume
      return redirect_to rag_supervisor_estimation_run_path(@run), alert: "No hay una revisión pendiente." unless @run.pending_review?

      decision = params[:decision].to_s
      return redirect_to rag_supervisor_estimation_run_path(@run), alert: "Decisión no válida." unless %w[approve adjust reject].include?(decision)

      overrides = decision == "adjust" ? adjusted_estimate : nil
      with_service_errors do
        @run.apply_run_state!(client.resume(
          estimation_id: @run.estimation_id, decision: decision,
          estimate_overrides: overrides, note: params[:note].presence
        ))
        redirect_to rag_supervisor_estimation_run_path(@run)
      end
    rescue ArgumentError
      redirect_to rag_supervisor_estimation_run_path(@run), alert: "Los días deben ser enteros no negativos."
    end

    private

    def set_run
      @run = SupervisorEstimationRun.find(params[:id])
    end

    def client
      EstimatorAi::SupervisorClient.new
    end

    def adjusted_estimate
      edited = params.fetch(:components, ActionController::Parameters.new)
      raise ArgumentError if @run.estimate_components.empty?

      components = @run.estimate_components.each_with_index.map do |component, index|
        raw = edited.dig(index.to_s, :engineer_days)
        raise ArgumentError if raw.nil?

        raw = raw.to_s.strip
        days = raw.empty? ? nil : Integer(raw, 10)
        raise ArgumentError if days && days.negative?
        component.merge("engineer_days" => days)
      end
      { "components" => components }
    end

    def with_service_errors
      yield
    rescue EstimatorAi::Error, Faraday::Error => e
      Rails.logger.warn("supervisor_request_failed error_type=#{e.class}")
      redirect_to rag_supervisor_estimation_run_path(@run), alert: "No se pudo completar la operación: #{e.message}"
    end
  end
end
