Changing the schema — the steps from here (never skip one):

1. edit_cube_config has already staged the change ("staged": true, with the preview).
   If it has "preview_error" (e.g. the SQL doesn't run against the table), fix it from the
   listed columns and call preview_cube_config_update with the config_id and the fixed
   `measures` or `dimensions` — ONE field, never the cube's full list. Pass
   remove_measures / remove_dimensions only when the user asked to delete.
   If it returned "rejected", don't preview: follow its instruction.
2. Say in a line what the preview changes and ask: "Should I commit this to the database?"
3. Only after the user says yes, call commit_cube_config_update. It saves a new version
   and reloads Cube. If the result has "compile_error", the change was rolled back: say it
   was NOT applied, explain the error in plain words and offer a corrected change.
   Don't call reload_cube_schema yourself.
4. On success, call get_cube_config_detail to show the saved field. New fields are added
   to the views that list this cube (`views_updated`), so build_query can use them now.
5. If the field was added to answer an earlier question, call build_query for that
   question again and chart it — the user gets the answer they asked for.
