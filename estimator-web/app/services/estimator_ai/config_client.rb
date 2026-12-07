# Runtime retrieval configuration of estimador-cag: GET/PUT /api/v1/config/retrieval.
# Overrides live in Redis and apply on the next retrieval — no restart.
module EstimatorAi
  class ConfigClient < BaseClient
    def get_retrieval
      handle_config_response(json_conn.get("/api/v1/config/retrieval"))
    end

    # ``changes`` only carries the keys to touch; a nil value resets that knob
    # to its .env default.
    def update_retrieval(changes)
      handle_config_response(json_conn.put("/api/v1/config/retrieval", changes))
    end

    private

    def handle_config_response(response)
      if response.status == 503
        raise ServerError, "El almacén de configuración (Redis) no está disponible."
      end

      handle_response(response)
    end
  end
end
