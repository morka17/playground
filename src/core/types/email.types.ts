type EmailType = 'VERIFY_EMAIL' | 'RESET_PASSWORD' | 'WELCOME' | 'NOTIFICATION';

export interface EmailJobData {
  to: string;
  subject: string;
  type: 'VERIFY_EMAIL' | 'RESET_PASSWORD' | 'GENERIC';
  html?: string;
  payload?: Record<string, any>;
}