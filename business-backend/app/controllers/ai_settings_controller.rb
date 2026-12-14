# Ajustes del servicio IA adaptados a estimador-cag: el servicio expone en runtime
# los toggles de retrieval (modo de búsqueda y reranking), no los modelos — estos
# se fijan en el .env del servicio. El cambio aplica en la siguiente búsqueda.
class AiSettingsController < ApplicationController
  SEARCH_MODES = %w[vector hybrid].freeze
  RERANK_VALUES = { "true" => true, "false" => false }.freeze

  def show
    load_config
  rescue EstimatorAi::Error, Faraday::Error => e
    flash.now[:alert] = "No se pudo leer la configuración del servicio IA: #{e.message}"
    render :show, status: :service_unavailable
  end

  def update
    changes = sanitized_changes
    return redirect_to(ai_settings_path, alert: "Valor no válido.") if changes.nil?

    EstimatorAi::ConfigClient.new.update_retrieval(changes)
    redirect_to ai_settings_path, notice: "Ajustes guardados. Aplican en la siguiente búsqueda."
  rescue EstimatorAi::InvalidRequest => e
    redirect_to ai_settings_path, alert: "Cambio rechazado: #{e.message}"
  rescue EstimatorAi::Error, Faraday::Error => e
    redirect_to ai_settings_path, alert: "El servicio IA no respondió: #{e.message}"
  end

  private

  def load_config
    payload = EstimatorAi::ConfigClient.new.get_retrieval
    @retrieval = payload["retrieval"] || {}
    @reranker_model = payload["reranker_model"]
  end

  # "" means "back to the .env default" (null); anything else must be a known value.
  def sanitized_changes
    mode = params[:search_mode].to_s
    rerank = params[:rerank].to_s
    return nil unless mode.empty? || SEARCH_MODES.include?(mode)
    return nil unless rerank.empty? || RERANK_VALUES.key?(rerank)

    { search_mode: mode.presence, rerank: rerank.empty? ? nil : RERANK_VALUES[rerank] }
  end
end
