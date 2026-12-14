require "test_helper"
require "webmock/minitest"

class RagGraphEstimationRunsControllerTest < ActionDispatch::IntegrationTest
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

  def estimate(days)
    { components: [ { name: "API", engineer_days: days, rationale: "median of refs" } ],
      total_engineer_days: days, confidence: "low", reasoning: "grounded" }
  end

  def paused_response(id)
    {
      estimation_id: id, state: "paused", status: "needs_review",
      pending_gate: { gate: "validation_review", estimation_id: id,
                      payload: { issues: [ "'API' estimate 4d is outside the plausible range" ] } },
      estimate: estimate(4), requirements: [ "Login con OAuth" ],
      budget_matches: [ { component: "API", reference_budget_id: "BUD-1", amount: 80, distance: 0.21 } ],
      errors: [ "'API' estimate 4d is outside the plausible range" ]
    }
  end

  def json(body) = { status: 200, body: body.to_json, headers: { "Content-Type" => "application/json" } }

  test "start pauses at the gate, then resumes with edited days and the comment" do
    stub_request(:post, %r{/v1/estimate/graph$})
      .with(headers: { "X-API-Key" => "test-key" })
      .to_return { |req| json(paused_response(JSON.parse(req.body).fetch("estimation_id"))) }

    post rag_graph_estimation_runs_path, params: { graph_estimation_run: { transcript: "Proyecto " * 20 } }
    run = Rag::GraphEstimationRun.order(:id).last
    assert_redirected_to rag_graph_estimation_run_path(run)
    assert run.paused?

    get rag_graph_estimation_run_path(run)
    assert_response :success
    assert_match "outside the plausible range", response.body
    assert_match "BUD-1", response.body
    assert_select "input[name='components[0][engineer_days]'][value='4']"

    resume = stub_request(:post, %r{/v1/estimate/graph/#{run.estimation_id}/resume$})
      .with(headers: { "X-API-Key" => "test-key" }, body: {
        validated: true, comment: "ok cliente",
        estimate_overrides: { components: [ { name: "API", engineer_days: 10, rationale: "median of refs" } ] }
      })
      .to_return(json(paused_response(run.estimation_id).merge(
        state: "completed", status: "validated", pending_gate: nil, estimate: estimate(10),
        review_decision: { validated: true, comment: "ok cliente", remaining_issues: [] }
      )))

    post resume_rag_graph_estimation_run_path(run), params: {
      decision: "validate", comment: "ok cliente", components: { "0" => { engineer_days: "10" } }
    }
    assert_requested resume
    run.reload
    assert run.completed?
    assert_equal "validated", run.status

    get rag_graph_estimation_run_path(run)
    assert_match "ok cliente", response.body
    assert_select "input[name='components[0][engineer_days]']", count: 0
  end

  test "unchanged days send no overrides and 'needs_review' keeps the status" do
    run = Rag::GraphEstimationRun.create!(transcript: "x" * 100, estimation_id: SecureRandom.uuid)
    run.apply_run_state!(JSON.parse(paused_response(run.estimation_id).to_json))
    resume = stub_request(:post, %r{/resume$})
      .with(body: { validated: false })
      .to_return(json(paused_response(run.estimation_id).merge(state: "completed", pending_gate: nil)))

    post resume_rag_graph_estimation_run_path(run), params: {
      decision: "needs_review", components: { "0" => { engineer_days: "4" } }
    }
    assert_requested resume
    assert_equal "needs_review", run.reload.status
  end

  test "negative days and non-paused runs never reach the service" do
    run = Rag::GraphEstimationRun.create!(transcript: "x" * 100, estimation_id: SecureRandom.uuid)
    run.apply_run_state!(JSON.parse(paused_response(run.estimation_id).to_json))
    post resume_rag_graph_estimation_run_path(run), params: {
      decision: "validate", components: { "0" => { engineer_days: "-2" } }
    }
    assert_match "no negativos", flash[:alert]

    run.update!(graph_state: "completed")
    post resume_rag_graph_estimation_run_path(run), params: { decision: "validate" }
    assert_match "No hay una revisión pendiente", flash[:alert]
  end

  test "refresh recovers the snapshot and a 409 is reported" do
    run = Rag::GraphEstimationRun.create!(transcript: "x" * 100, estimation_id: SecureRandom.uuid)
    stub_request(:get, %r{/v1/estimate/graph/#{run.estimation_id}/state$})
      .to_return(json(paused_response(run.estimation_id)))
    post refresh_rag_graph_estimation_run_path(run)
    assert run.reload.paused?

    stub_request(:post, %r{/resume$}).to_return(status: 409, body: { detail: "No pending" }.to_json,
                                                 headers: { "Content-Type" => "application/json" })
    post resume_rag_graph_estimation_run_path(run), params: { decision: "validate" }
    assert_match "ya no está pendiente", flash[:alert]
  end
end
