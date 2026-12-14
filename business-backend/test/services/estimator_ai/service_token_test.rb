require "test_helper"
require "webmock/minitest"

module EstimatorAi
  # The shared service token the business backend sends to the AI service on
  # every call, plus the 401 mapping that goes with it.
  class ServiceTokenTest < ActiveSupport::TestCase
    JSON_HEADERS = { "Content-Type" => "application/json" }.freeze

    setup do
      WebMock.disable_net_connect!
      @config = Rails.application.config.estimator_ai
      @original_token = @config.service_token
      @original_estimate_key = @config.estimate_api_key
      @config.service_token = "test-service-token"

      @request = Estimation::Request.new(
        description: "Mobile app with login, chat and push notifications",
        project_type: "mobile_app",
        detail_level: "medium",
        output_format: "phases_table"
      )
    end

    teardown do
      @config.service_token = @original_token
      @config.estimate_api_key = @original_estimate_key
      WebMock.reset!
      WebMock.allow_net_connect!
    end

    test "every client sends the service token, not just the RAG one" do
      stub = stub_request(:post, "http://ai-test/api/v1/estimate")
        .with(headers: { "X-Service-Token" => "test-service-token" })
        .to_return(status: 200, body: { result: {}, prompt_version: "v1", cached: false }.to_json,
                   headers: JSON_HEADERS)

      EstimatorAi::EstimationsClient.new(base_url: "http://ai-test").estimate(@request)

      assert_requested stub
    end

    test "the RAG client sends BOTH the service token and its API key" do
      @config.estimate_api_key = "test-estimate-key"

      stub = stub_request(:post, %r{/v1/estimate/stages/reformulate})
        .with(headers: { "X-Service-Token" => "test-service-token", "X-API-Key" => "test-estimate-key" })
        .to_return(status: 200, body: {}.to_json, headers: JSON_HEADERS)

      EstimatorAi::RagEstimateClient.new.reformulate(transcript: "a transcript")

      assert_requested stub
    end

    test "no header is sent when the token is not configured" do
      @config.service_token = nil

      stub = stub_request(:post, "http://ai-test/api/v1/estimate")
        .with { |req| !req.headers.key?("X-Service-Token") }
        .to_return(status: 200, body: { result: {}, prompt_version: "v1", cached: false }.to_json,
                   headers: JSON_HEADERS)

      EstimatorAi::EstimationsClient.new(base_url: "http://ai-test").estimate(@request)

      assert_requested stub
    end

    test "a 401 raises Unauthorized with an actionable message" do
      stub_request(:post, "http://ai-test/api/v1/estimate")
        .to_return(status: 401,
                   body: { detail: { reason: "invalid_service_token", message: "nope" } }.to_json,
                   headers: JSON_HEADERS)

      # Build the client first: the error classes live in base_client.rb and are
      # only autoloaded together with it.
      client = EstimatorAi::EstimationsClient.new(base_url: "http://ai-test")

      err = assert_raises(EstimatorAi::Unauthorized) { client.estimate(@request) }

      assert_includes err.message, "invalid_service_token"
      assert_includes err.message, "AI_SERVICE_TOKEN"
    end

    test "a rejected service token on a keyed endpoint is not reported as a wrong API key" do
      @config.estimate_api_key = "test-estimate-key"
      stub_request(:post, %r{/v1/estimate/stages/reformulate})
        .to_return(status: 401,
                   body: { detail: { reason: "invalid_service_token", message: "nope" } }.to_json,
                   headers: JSON_HEADERS)

      client = EstimatorAi::RagEstimateClient.new

      err = assert_raises(EstimatorAi::Unauthorized) { client.reformulate(transcript: "a transcript") }

      assert_includes err.message, "AI_SERVICE_TOKEN"
    end

    test "multipart requests also carry the default headers" do
      session_id = "11111111-1111-4111-8111-111111111111"
      stub = stub_request(:post, "http://ai-test/sessions/#{session_id}/estimate")
        .with(headers: { "X-Service-Token" => "test-service-token" })
        .to_return(status: 200, body: {}.to_json, headers: JSON_HEADERS)

      conversation = Conversation::Request.new(
        transcript: "Conversational transcript long enough to clear validation.",
        project_type: "web_saas",
        detail_level: "medium",
        output_format: "phases_table"
      )
      EstimatorAi::SessionsClient.new(base_url: "http://ai-test").estimate_in_session(session_id, conversation)

      assert_requested stub
    end
  end
end
