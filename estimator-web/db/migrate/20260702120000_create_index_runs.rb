# Corpus / Índice adapted to estimador-cag: a run is either an async catalog
# ingestion (/api/v1/ingestion/runs + /jobs/{id}) or a synchronous budget JSON
# indexed through /embeddings/ingest.
class CreateIndexRuns < ActiveRecord::Migration[8.0]
  def change
    create_table :index_runs do |t|
      t.string :kind, null: false, default: "catalog"
      t.string :source_name
      t.string :job_id
      t.string :status, null: false, default: "pending"
      t.integer :documents_count, null: false, default: 0
      t.text :error_message
      t.jsonb :payload, null: false, default: {}
      t.timestamps
    end
    add_index :index_runs, :job_id
    add_index :index_runs, :created_at
  end
end
