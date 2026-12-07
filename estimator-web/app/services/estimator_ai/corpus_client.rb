# Corpus / Índice adapted to estimador-cag: one budget per POST /embeddings/ingest
# (synchronous: chunk + embed + persist). Async catalog ingestion lives in
# IngestionClient.
module EstimatorAi
  class CorpusClient < BaseClient
    DuplicateDocument = Class.new(Error)

    def ingest_budget(budget:, source_path:, chunk_type: "budget_component")
      response = json_conn.post("/embeddings/ingest", {
        source_path: source_path, document_type: "historical_budget",
        content: budget, chunk_type: chunk_type
      })
      if response.status == 409
        raise DuplicateDocument, "Ya estaba ingerido (document_id #{response.body['document_id']})."
      end

      handle_response(response)
    end
  end
end
