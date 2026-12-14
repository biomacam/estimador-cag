require "faraday"
require "faraday/multipart"

# Foundation of the EstimatorAi namespace: the ONLY layer that talks HTTP to
# the FastAPI service. Every context client (EstimationsClient, SessionsClient,
# EmbeddingsClient, IngestionClient) inherits the Faraday connections, the
# response → typed-error mapping and the shared error taxonomy from here.
#
# Mirrors the estimator's ``foundation/`` layer: no business logic, no opinion
# about what the payloads mean — that belongs to the context POROs.
module EstimatorAi
  # Shared error taxonomy. Contexts rescue these (never Faraday directly,
  # except the transport-level ConnectionFailed/TimeoutError).
  Error              = Class.new(StandardError)
  InvalidRequest     = Class.new(Error)
  GuardrailViolation = Class.new(Error)
  SessionNotFound    = Class.new(Error)
  ServerError        = Class.new(Error)
  # The AI service rejected our credentials: either the shared X-Service-Token or
  # an X-API-Key. Almost always a configuration mismatch between the two services
  # rather than a runtime failure, so it gets its own class instead of being
  # lumped into ServerError.
  Unauthorized       = Class.new(Error)

  GUARDRAIL_REASONS = %w[moderation prompt_injection pii].freeze

  # Header carrying the shared service token. Sent on every request; the AI
  # service enforces it as middleware for the whole app.
  SERVICE_TOKEN_HEADER = "X-Service-Token".freeze

  class BaseClient
    def initialize(base_url: Rails.application.config.estimator_ai.base_url,
                   timeout:  Rails.application.config.estimator_ai.timeout,
                   default_headers: {})
      @base_url = base_url
      @timeout  = timeout
      # Headers applied to every request of this client. The service token is
      # merged in for ALL clients (the AI service checks it app-wide), while a
      # subclass may add its own, e.g. EstimateKeyClient's X-API-Key for the RAG
      # routers. Subclass headers win on conflict.
      @default_headers = service_token_header.merge(default_headers)
    end

    private

    # Blank token -> no header. That is the normal state when the AI service runs
    # locally with the check disabled, and sending an empty header would be
    # indistinguishable from sending a wrong one.
    def service_token_header
      token = Rails.application.config.estimator_ai.service_token
      return {} if token.blank?

      { SERVICE_TOKEN_HEADER => token }
    end

    def json_conn
      @json_conn ||= Faraday.new(url: @base_url) do |f|
        f.request  :json
        f.response :json
        f.headers.update(@default_headers)
        f.options.timeout = @timeout
        f.adapter Faraday.default_adapter
      end
    end

    def multipart_conn
      @multipart_conn ||= Faraday.new(url: @base_url) do |f|
        f.request  :multipart
        f.request  :url_encoded
        f.response :json
        # Multipart requests must carry the same default headers, otherwise they
        # go out without the service token and the AI service answers 401.
        f.headers.update(@default_headers)
        f.options.timeout = @timeout
        f.adapter Faraday.default_adapter
      end
    end

    def handle_response(response)
      case response.status
      when 200, 202
        response.body
      when 400
        detail = extract_detail(response.body)
        reason = detail.is_a?(Hash) ? detail["reason"] : nil
        if GUARDRAIL_REASONS.include?(reason)
          message = detail.is_a?(Hash) ? detail["message"] || reason : reason
          raise GuardrailViolation, "Input rejected (#{reason}): #{message}"
        else
          raise InvalidRequest, detail.to_s
        end
      when 401
        # Before this branch a 401 fell through to the catch-all and surfaced as
        # "unexpected status 401", which said nothing about the real cause. The
        # message names both possibilities because the two auth layers are
        # independent and either can be the culprit.
        detail = extract_detail(response.body)
        reason = detail.is_a?(Hash) ? detail["reason"] : nil
        raise Unauthorized,
              "AI service rejected our credentials (#{reason || 'unauthorized'}). " \
              "Check that AI_SERVICE_TOKEN matches on both services, and that " \
              "ESTIMATE_API_KEY is set for the RAG endpoints."
      when 404
        raise SessionNotFound, extract_detail(response.body).to_s
      when 415, 422
        raise InvalidRequest, extract_detail(response.body).to_s
      when 500
        # The embeddings endpoints return actionable 500 details (e.g. a
        # missing API key for a chunking strategy) — surface them.
        detail = extract_detail(response.body).to_s
        raise ServerError, detail.presence || "unexpected status 500"
      when 502
        raise ServerError, "Upstream LLM call failed"
      else
        raise ServerError, "unexpected status #{response.status}"
      end
    end

    def extract_detail(body)
      return body unless body.is_a?(Hash)
      body["detail"] || body
    end
  end
end
