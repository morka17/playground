import path from 'path';
import { readFileSync } from 'fs';

export type TemplateName = 'email-verification' | 'forgot-password';

export function renderEmailTemplate(template: TemplateName, variables: Record<string, string>): string {
  // Fixed: Remove the extra 'utils' segment from the path
  const templatePath = path.join(__dirname, '..', 'templates', 'html', 'templates', `${template}.html`);
  let html = readFileSync(templatePath, 'utf8');
  
  for (const [key, value] of Object.entries(variables)) {
    html = html.replace(new RegExp(`{{${key}}}`, 'g'), value);
  }
  
  return html;
}