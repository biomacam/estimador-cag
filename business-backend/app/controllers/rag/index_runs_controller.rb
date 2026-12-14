# Corpus / Índice adapted to estimador-cag. Two ways to add knowledge to the
# vector DB, both supported by the service IA:
#   * catalog: POST /api/v1/ingestion/runs (202 + job_id) — the show page POLLS
#     the `progress` member action until the job completes or fails;
#   * budget_json: POST /embeddings/ingest per budget — synchronous, the chunks
#     created per document are shown right away.
module Rag
  class IndexRunsController < ApplicationController
    INGEST_TIMEOUT_SECONDS = 120

    def index
      @runs = Rag::IndexRun.recent.limit(30)
    end

    def new
      @source_name = "presupuestos_json"
      @chunk_type = "budget_component"
      @documents_json = EXAMPLE_JSON
    end

    def create
      params[:kind] == "budget_json" ? create_from_json : create_from_catalog
    end

    def show
      @run = Rag::IndexRun.find(params[:id])
    end

    # Polled by the show page (JSON) while a catalog job runs.
    def progress
      @run = Rag::IndexRun.find(params[:id])
      if @run.catalog? && !@run.finished?
        snapshot = EstimatorAi::IngestionClient.new.job_status(@run.job_id)
        @run.update!(status: snapshot["status"], documents_count: snapshot["documents_count"].to_i,
                     error_message: snapshot["error_message"], payload: snapshot)
      end
      render json: { status: @run.status, finished: @run.finished?,
                     documents_count: @run.documents_count, error_message: @run.error_message }
    rescue EstimatorAi::IngestionClient::Error, Faraday::Error => e
      render json: { status: @run&.status || "unknown", finished: false, error: e.class.to_s }
    end

    private

    def create_from_catalog
      @source_name = params[:source_name].to_s.strip
      response = EstimatorAi::IngestionClient.new.trigger_ingestion(source_name: @source_name)
      run = Rag::IndexRun.create!(kind: "catalog", source_name: @source_name,
                                  job_id: response["job_id"], status: response["status"].presence || "pending")
      redirect_to rag_index_run_path(run)
    rescue EstimatorAi::IngestionClient::UnknownSource
      render_new_with_alert("La fuente «#{@source_name}» no existe en el catálogo del servicio IA.")
    rescue EstimatorAi::IngestionClient::NotIncluded => e
      render_new_with_alert("La fuente «#{@source_name}» no está incluida en el catálogo (decisión: #{e.message}).")
    rescue EstimatorAi::IngestionClient::Error, Faraday::Error => e
      render_new_with_alert("No se pudo lanzar la ingesta: #{e.message}", :service_unavailable)
    end

    def create_from_json
      @chunk_type = Rag::IndexRun::CHUNK_TYPES.include?(params[:chunk_type]) ? params[:chunk_type] : "budget_component"
      @documents_json = params[:documents_json].to_s
      parsed = JSON.parse(@documents_json)
      documents = parsed.is_a?(Array) ? parsed : [ parsed ]
      unless documents.any? && documents.all? { |d| d.is_a?(Hash) }
        return render_new_with_alert("Pega un presupuesto (objeto JSON) o un array de presupuestos.")
      end

      results = documents.map { |budget| ingest_one(budget) }
      ok = results.count { |r| r["error"].nil? }
      status = ok == results.size ? "completed" : (ok.zero? ? "failed" : "partial")
      run = Rag::IndexRun.create!(kind: "budget_json", status: status, documents_count: ok,
                                  payload: { "chunk_type" => @chunk_type, "results" => results })
      redirect_to rag_index_run_path(run)
    rescue JSON::ParserError => e
      render_new_with_alert("JSON inválido: #{e.message}")
    end

    def ingest_one(budget)
      budget_id = budget["budget_id"].to_s
      source_path = "estimator-web/#{@chunk_type}/#{budget_id.presence || SecureRandom.uuid}.json"
      result = corpus_client.ingest_budget(budget: budget, source_path: source_path, chunk_type: @chunk_type)
      result.merge("budget_id" => budget_id, "source_path" => source_path)
    rescue EstimatorAi::Error, Faraday::Error => e
      { "budget_id" => budget_id, "source_path" => source_path, "error" => e.message.to_s.truncate(300) }
    end

    def corpus_client
      @corpus_client ||= EstimatorAi::CorpusClient.new(timeout: INGEST_TIMEOUT_SECONDS)
    end

    def render_new_with_alert(message, status = :unprocessable_entity)
      @source_name ||= "presupuestos_json"
      @chunk_type ||= "budget_component"
      @documents_json ||= EXAMPLE_JSON
      flash.now[:alert] = message
      render :new, status: status
    end

    EXAMPLE_JSON = <<~JSON.freeze
      {
        "budget_id": "NEW-2025-9100",
        "client_metadata": { "name": "Nueva Cuenta S.L.", "sector": "finance", "country": "ES" },
        "project_summary": "New historical project to add to the corpus",
        "main_technology": "Python",
        "year": 2025,
        "total_estimated_hours": 200,
        "components": [
          { "component_id": "AUTH-001", "name": "OAuth2 login", "description": "Auth backend",
            "module": "Authentication & Access", "tech_stack": ["Python"], "estimated_hours": 120,
            "complexity": "medium", "dependencies": [] },
          { "component_id": "RECON-001", "name": "Payment reconciliation", "description": "Nightly batch",
            "module": "Payments & Billing", "tech_stack": ["Python"], "estimated_hours": 80,
            "complexity": "medium", "dependencies": [] }
        ]
      }
    JSON
  end
end
