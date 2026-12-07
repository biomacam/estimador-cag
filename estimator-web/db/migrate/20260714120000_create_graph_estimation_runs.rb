# S13 graph runs adapted to estimador-cag: one human gate (validation review),
# the full service response kept in payload so the view cannot drift from it.
class CreateGraphEstimationRuns < ActiveRecord::Migration[8.0]
  def change
    create_table :graph_estimation_runs do |t|
      t.text   :transcript, null: false
      t.string :estimation_id, null: false
      t.string :graph_state, null: false, default: "starting"
      t.string :status
      t.jsonb  :payload, null: false, default: {}
      t.timestamps
    end
    add_index :graph_estimation_runs, :estimation_id, unique: true
    add_index :graph_estimation_runs, :created_at
  end
end
