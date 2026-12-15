CREATE VERTEX TYPE TextualForm IF NOT EXISTS;

CREATE PROPERTY TextualForm.id IF NOT EXISTS STRING
  (mandatory true, notnull true);
CREATE PROPERTY TextualForm.text IF NOT EXISTS STRING
  (mandatory true, notnull true, min 1);
CREATE PROPERTY TextualForm.language IF NOT EXISTS STRING
  (mandatory true, notnull true, default 'en', min 2);
CREATE PROPERTY TextualForm.created_at IF NOT EXISTS DATETIME
  (mandatory true, notnull true);
CREATE PROPERTY TextualForm.updated_at IF NOT EXISTS DATETIME
  (mandatory true, notnull true);

CREATE INDEX IF NOT EXISTS ON TextualForm (id) UNIQUE_HASH;
CREATE INDEX IF NOT EXISTS ON TextualForm (language, text) UNIQUE;
