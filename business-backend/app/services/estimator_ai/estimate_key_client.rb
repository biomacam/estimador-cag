module EstimatorAi
  # Base for the /v1/estimate/* endpoints, which require ESTIMATE_API_KEY.
  class EstimateKeyClient < BaseClient
    def initialize(timeout: Rails.application.config.estimator_ai.timeout)
      @api_key = Rails.application.config.estimator_ai.estimate_api_key
      super(timeout: timeout, default_headers: { "X-API-Key" => @api_key.to_s })
    end

    private

    def post_json(path, body = nil)
      handle_estimate_response(authenticated_conn.post(path, body))
    end

    def get_json(path)
      handle_estimate_response(authenticated_conn.get(path))
    end

    def authenticated_conn
      raise InvalidRequest, "Configura ESTIMATE_API_KEY en Rails y en el servicio IA." if @api_key.blank?

      json_conn
    end

    def handle_estimate_response(response)
      case response.status
      when 401
        # A rejected service token is a different problem from a wrong API key.
        return handle_response(response) if service_token_rejected?(response)

        raise InvalidRequest, "La clave ESTIMATE_API_KEY no coincide con la del servicio IA."
      when 409
        raise InvalidRequest, "La operación ya no está pendiente. Actualiza el estado desde el checkpoint."
      when 429
        raise ServerError, "Se ha superado el límite de peticiones del servicio IA; reintenta en un minuto."
      when 503
        detail = extract_detail(response.body).to_s
        raise ServerError, detail.presence || "El servicio IA o una de sus dependencias no está disponible."
      else
        handle_response(response)
      end
    end

    def service_token_rejected?(response)
      detail = extract_detail(response.body)
      detail.is_a?(Hash) && detail["reason"] == "invalid_service_token"
    end
  end
end
