class CreateSupervisorEstimationRuns < ActiveRecord::Migration[8.0]
  def change
    create_table :supervisor_estimation_runs do |t|
      t.text :transcript, null: false
      t.string :estimation_id, null: false
      t.string :run_state, null: false, default: "starting"
      t.string :status
      t.jsonb :payload, null: false, default: {}
      t.timestamps
    end
    add_index :supervisor_estimation_runs, :estimation_id, unique: true
    add_index :supervisor_estimation_runs, [ :run_state, :status ]
  end
end
