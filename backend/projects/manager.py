from database.db import sup


class ProjectManager:
    def __init__(self):
        self.db = sup

    def get_project(self, project_id: str, email: str):
        response = (
            self.db.table("taut_projects")
            .select("*")
            .eq("id", project_id)
            .eq("email", email)
            .limit(1)
            .execute()
        )

        if not response.data:
            return None

        return response.data[0]