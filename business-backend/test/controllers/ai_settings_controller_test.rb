require "test_helper"
require "webmock/minitest"

class AiSettingsControllerTest < ActionDispatch::IntegrationTest
  setup { WebMock.disable_net_connect! }

  teardown do
    WebMock.reset!
    WebMock.allow_net_connect!
  end

  def snapshot(mode: "hybrid", overridden: true)
    {
      retrieval: {
        RETRIEVAL_SEARCH_MODE: { effective: mode, default: "vector", overridden: overridden },
        RERANKER_ENABLED: { effective: false, default: true, overridden: true }
      },
      reranker_model: "cross-encoder/mmarco"
    }
  end

  def json(status, body) = { status: status, body: body.to_json, headers: { "Content-Type" => "application/json" } }

  test "show renders effective, default and override state of each toggle" do
    stub_request(:get, %r{/api/v1/config/retrieval$}).to_return(json(200, snapshot))
    get ai_settings_path
    assert_response :success
    assert_select "select[name='search_mode'] option[selected][value='hybrid']"
    assert_select "select[name='rerank'] option[selected][value='false']"
    assert_match "Por defecto del servicio (vector)", response.body
    assert_match "cross-encoder/mmarco", response.body
  end

  test "update sends typed values and blank resets to the default" do
    put_stub = stub_request(:put, %r{/api/v1/config/retrieval$})
      .with(body: { search_mode: nil, rerank: true })
      .to_return(json(200, snapshot))
    patch ai_settings_path, params: { search_mode: "", rerank: "true" }
    assert_requested put_stub
    assert_redirected_to ai_settings_path
  end

  test "unknown values are rejected locally and service outages are reported" do
    patch ai_settings_path, params: { search_mode: "bm25", rerank: "" }
    assert_equal "Valor no válido.", flash[:alert]

    stub_request(:get, %r{/api/v1/config/retrieval$}).to_raise(Faraday::ConnectionFailed.new("down"))
    get ai_settings_path
    assert_response :service_unavailable
    assert_match "No se pudo leer", response.body
  end
end
