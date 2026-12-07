require "test_helper"
require "webmock/minitest"

class RagIndexRunsControllerTest < ActionDispatch::IntegrationTest
  setup { WebMock.disable_net_connect! }

  teardown do
    WebMock.reset!
    WebMock.allow_net_connect!
  end

  def json(status, body) = { status: status, body: body.to_json, headers: { "Content-Type" => "application/json" } }

  test "catalog ingestion creates a job and the progress endpoint polls it to completion" do
    stub_request(:post, %r{/api/v1/ingestion/runs$})
      .with(body: { source_name: "presupuestos_json" })
      .to_return(json(202, { job_id: "job-1", source_name: "presupuestos_json", status: "pending" }))

    post rag_index_runs_path, params: { kind: "catalog", source_name: "presupuestos_json" }
    run = Rag::IndexRun.order(:id).last
    assert_redirected_to rag_index_run_path(run)
    assert_equal "job-1", run.job_id

    get rag_index_run_path(run)
    assert_select "[data-controller='index-run-poller']"

    stub_request(:get, %r{/api/v1/ingestion/jobs/job-1$})
      .to_return(json(200, { job_id: "job-1", status: "completed", documents_count: 17 }))
    get progress_rag_index_run_path(run)
    body = JSON.parse(response.body)
    assert body["finished"]
    assert_equal 17, run.reload.documents_count
  end

  test "a source excluded by the catalog is reported" do
    stub_request(:post, %r{/api/v1/ingestion/runs$})
      .to_return(json(400, { detail: { reason: "source_not_included", decision: "exclude" } }))
    post rag_index_runs_path, params: { kind: "catalog", source_name: "rate_card_xlsx" }
    assert_response :unprocessable_entity
    assert_match "exclude", response.body
  end

  test "budget JSON is indexed per document and duplicates are reported" do
    ok = { budget_id: "NEW-1", client_metadata: { name: "A", sector: "finance", country: "ES" } }
    dup = ok.merge(budget_id: "OLD-1")
    stub_request(:post, %r{/embeddings/ingest$})
      .with { |req| JSON.parse(req.body).dig("content", "budget_id") == "NEW-1" }
      .to_return(json(200, { document_id: 9, chunks_created: 2, embedding_dimension: 1536, ingestion_time_ms: 40 }))
    stub_request(:post, %r{/embeddings/ingest$})
      .with { |req| JSON.parse(req.body).dig("content", "budget_id") == "OLD-1" }
      .to_return(json(409, { detail: "Document already ingested", document_id: 3 }))

    post rag_index_runs_path, params: { kind: "budget_json", chunk_type: "historical_task",
                                        documents_json: [ ok, dup ].to_json }
    run = Rag::IndexRun.order(:id).last
    assert_equal "partial", run.status
    assert_equal 2, run.chunks_added

    get rag_index_run_path(run)
    assert_match "Ya estaba ingerido (document_id 3)", response.body
    assert_match "historical_task", response.body
  end

  test "invalid JSON re-renders the form without calling the service" do
    post rag_index_runs_path, params: { kind: "budget_json", documents_json: "{nope" }
    assert_response :unprocessable_entity
    assert_match "JSON inválido", response.body
  end
end
