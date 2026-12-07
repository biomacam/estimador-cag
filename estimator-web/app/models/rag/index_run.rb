# One corpus expansion. ``catalog`` runs are async ingestion jobs in the IA
# service (polled until completed/failed); ``budget_json`` runs index budgets
# synchronously through /embeddings/ingest, one result per document in payload.
module Rag
  class IndexRun < ApplicationRecord
    self.table_name = "index_runs"

    KINDS = %w[catalog budget_json].freeze
    TERMINAL_STATUSES = %w[completed failed partial].freeze
    CHUNK_TYPES = %w[budget_component historical_task].freeze
    KNOWN_SOURCES = %w[presupuestos_json transcripciones_txt rate_card_xlsx].freeze

    validates :kind, inclusion: { in: KINDS }
    validates :source_name, presence: true, if: -> { kind == "catalog" }

    scope :recent, -> { order(created_at: :desc) }

    def catalog? = kind == "catalog"
    def finished? = TERMINAL_STATUSES.include?(status)
    def results = Array(payload["results"])
    def chunks_added = results.sum { |r| r["chunks_created"].to_i }
  end
end
