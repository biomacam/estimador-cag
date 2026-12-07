require "test_helper"
require "webmock/minitest"

class RagSupervisorEstimationRunsControllerTest < ActionDispatch::IntegrationTest
  setup do
    @old_key = Rails.application.config.estimator_ai.estimate_api_key
    Rails.application.config.estimator_ai.estimate_api_key = "test-key"
    WebMock.disable_net_connect!
  end

  teardown do
    Rails.application.config.estimator_ai.estimate_api_key = @old_key
    WebMock.reset!
    WebMock.allow_net_connect!
  end

  def paused_response(id)
    {
      estimation_id: id, state: "paused", status: "awaiting_human_review",
      pending_review: { reasons: [ "confidence too low" ], confidence: 0.4, threshold: 0.7 },
      estimate: { components: [ { name: "API", rationale: "Backend", engineer_days: 4 } ], total_engineer_days: 4 },
      routing_history: [ { step: 0, next_agent: "extractor", source: "llm", reason: "first" } ],
      agent_contributions: [ { agent: "extractor", action: "extract", outcome: "ok", summary: "done" } ]
    }
  end

  def stub_start
    stub_request(:post, %r{/v1/estimate/supervisor$})
      .with(headers: { "X-API-Key" => "test-key" })
      .to_return do |request|
        id = JSON.parse(request.body).fetch("estimation_id")
        { status: 200, body: paused_response(id).to_json, headers: { "Content-Type" => "application/json" } }
      end
  end

  test "start displays the persisted review and resumes with edited components" do
    stub_start
    post rag_supervisor_estimation_runs_path, params: { supervisor_estimation_run: { transcript: "Proyecto " * 20 } }
    run = Rag::SupervisorEstimationRun.order(:id).last
    assert_redirected_to rag_supervisor_estimation_run_path(run)
    assert run.pending_review?

    get rag_supervisor_estimation_runs_path
    assert_match "confidence too low", response.body
    get rag_supervisor_estimation_run_path(run)
    assert_response :success
    assert_match "extractor", response.body
    assert_match "Backend", response.body

    completed = paused_response(run.estimation_id).merge(
      state: "completed", status: "validated", pending_review: nil,
      human_decision: { decision: "adjust", note: "revisado" },
      estimate: { components: [ { name: "API", rationale: "Backend", engineer_days: 7 } ], total_engineer_days: 7 }
    )
    request = stub_request(:post, %r{/v1/estimate/supervisor/#{run.estimation_id}/resume$})
      .with(headers: { "X-API-Key" => "test-key" }, body: {
        decision: "adjust", note: "revisado",
        estimate_overrides: { components: [ { name: "API", rationale: "Backend", engineer_days: 7 } ] }
      }).to_return(status: 200, body: completed.to_json, headers: { "Content-Type" => "application/json" })
    post resume_rag_supervisor_estimation_run_path(run), params: {
      decision: "adjust", note: "revisado", components: { "0" => { engineer_days: "7" } }
    }
    assert_requested request
    assert_equal "validated", run.reload.status
    assert_equal 7, run.estimate["total_engineer_days"]
    get rag_supervisor_estimation_run_path(run)
    assert_match "revisado", response.body
    assert_no_match "Ajustar y aprobar", response.body
  end

  test "invalid decisions and invalid adjustments do not call the service" do
    run = Rag::SupervisorEstimationRun.create!(transcript: "x" * 100, estimation_id: SecureRandom.uuid)
    run.apply_run_state!(JSON.parse(paused_response(run.estimation_id).to_json))
    post resume_rag_supervisor_estimation_run_path(run), params: { decision: "approve_typo" }
    assert_match "Decisión no válida", flash[:alert]
    post resume_rag_supervisor_estimation_run_path(run), params: {
      decision: "adjust", components: { "0" => { engineer_days: "-1" } }
    }
    assert_match "no negativos", flash[:alert]
    post resume_rag_supervisor_estimation_run_path(run), params: { decision: "adjust" }
    assert_match "no negativos", flash[:alert]
    assert run.reload.pending_review?
  end

  test "refresh recovers the checkpoint after a failed or timed out start" do
    run = Rag::SupervisorEstimationRun.create!(transcript: "x" * 100, estimation_id: SecureRandom.uuid)
    request = stub_request(:get, %r{/v1/estimate/supervisor/#{run.estimation_id}/state$})
      .with(headers: { "X-API-Key" => "test-key" })
      .to_return(status: 200, body: paused_response(run.estimation_id).to_json, headers: { "Content-Type" => "application/json" })
    post refresh_rag_supervisor_estimation_run_path(run)
    assert_requested request
    assert run.reload.pending_review?
  end

  test "missing key reports the configuration error without attempting a request" do
    Rails.application.config.estimator_ai.estimate_api_key = nil
    post rag_supervisor_estimation_runs_path, params: { supervisor_estimation_run: { transcript: "x" * 100 } }
    run = Rag::SupervisorEstimationRun.order(:id).last
    assert_redirected_to rag_supervisor_estimation_run_path(run)
    assert_match "ESTIMATE_API_KEY", flash[:alert]
    assert_equal "starting", run.run_state
  end

  test "a stale review reports the conflict and can be refreshed" do
    run = Rag::SupervisorEstimationRun.create!(transcript: "x" * 100, estimation_id: SecureRandom.uuid)
    run.apply_run_state!(JSON.parse(paused_response(run.estimation_id).to_json))
    stub_request(:post, %r{/v1/estimate/supervisor/#{run.estimation_id}/resume$})
      .to_return(status: 409, body: { detail: "No pending human gate" }.to_json,
                 headers: { "Content-Type" => "application/json" })
    post resume_rag_supervisor_estimation_run_path(run), params: { decision: "approve" }
    assert_match "Actualiza el estado", flash[:alert]
    assert run.reload.pending_review?
  end
end
