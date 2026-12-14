Rails.application.config.estimator_ai = ActiveSupport::OrderedOptions.new.tap do |c|
  c.base_url = ENV.fetch("ESTIMATOR_API_BASE_URL", "http://localhost:8000")
  c.timeout  = ENV.fetch("ESTIMATOR_AI_TIMEOUT", "180").to_i
  c.estimate_api_key = ENV.fetch("ESTIMATE_API_KEY", nil)

  # Shared service token (X-Service-Token header). Must match the FastAPI
  # service's AI_SERVICE_TOKEN. Unlike the key above it is sent on EVERY request,
  # because the FastAPI side enforces it as middleware across the whole app.
  # Blank is valid and means "the AI service has the check disabled", the normal
  # state when running it locally outside Docker.
  c.service_token = ENV.fetch("AI_SERVICE_TOKEN", nil)
end
