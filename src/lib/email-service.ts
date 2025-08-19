import sgMail from '@sendgrid/mail';
import nodemailer from 'nodemailer';
import envConfig from '../config/env.config';
import { 
  EmailMessage, 
  EmailServiceInterface, 
  EmailProvider,
  NodemailerConfig 
} from '../core/types/email-provider.types';
import { logger } from '../utils/utils.logger';

class SendGridService implements EmailServiceInterface {
  constructor() {
    if (!envConfig.sendGridApiKey) {
      throw new Error('SendGrid API key is required');
    }
    sgMail.setApiKey(envConfig.sendGridApiKey);
  }

  async send(message: EmailMessage): Promise<void> {
    try {
      await sgMail.send({
        to: message.to,
        from: message.from,
        subject: message.subject,
        html: message.html,
        text: message.text,
      });
      logger.info(`Email sent successfully via SendGrid to: ${message.to}`);
    } catch (error: any) {
      logger.error('SendGrid email error:', error);
      throw new Error(`SendGrid email failed: ${error.message}`);
    }
  }
}

class NodemailerService implements EmailServiceInterface {
  private transporter: nodemailer.Transporter;

  constructor() {
    if (!envConfig.nodeMailerUser || !envConfig.nodeMailerPassword) {
      throw new Error('Nodemailer credentials are required');
    }

    const config: NodemailerConfig = {
      host: envConfig.nodeMailerHost,
      port: envConfig.nodeMailerPort,
      secure: false, // Always false for port 587
      auth: {
        user: envConfig.nodeMailerUser,
        pass: envConfig.nodeMailerPassword,
      },
      tls: {
        rejectUnauthorized: false
      },
      connectionTimeout: 30000, // 30 seconds
      greetingTimeout: 15000,   // 15 seconds
      socketTimeout: 30000,     // 30 seconds
    };

    this.transporter = nodemailer.createTransport(config);
    
    // Log the configuration for debugging (without password)
    logger.info('Nodemailer configured with:', {
      host: config.host,
      port: config.port,
      secure: config.secure,
      user: config.auth.user
    });
  }

  async send(message: EmailMessage): Promise<void> {
    try {
      const info = await this.transporter.sendMail({
        from: message.from,
        to: message.to,
        subject: message.subject,
        html: message.html,
        text: message.text,
      });
      
      logger.info(`Email sent successfully via Nodemailer to: ${message.to}, MessageId: ${info.messageId}`);
    } catch (error: any) {
      logger.error('Nodemailer email error:', error);
      throw new Error(`Nodemailer email failed: ${error.message}`);
    }
  }

  async verifyConnection(): Promise<boolean> {
    try {
      await this.transporter.verify();
      logger.info('Nodemailer connection verified successfully');
      return true;
    } catch (error: any) {
      logger.error('Nodemailer connection verification failed:', error);
      return false;
    }
  }
}

class EmailService {
  private provider: EmailServiceInterface;
  private currentProvider: EmailProvider;

  constructor(provider?: EmailProvider) {
    this.currentProvider = provider || (envConfig.emailProvider as EmailProvider);
    this.provider = this.createProvider(this.currentProvider);
  }

  private createProvider(providerType: EmailProvider): EmailServiceInterface {
    switch (providerType) {
      case 'sendgrid':
        return new SendGridService();
      case 'nodemailer':
        return new NodemailerService();
      default:
        throw new Error(`Unsupported email provider: ${providerType}`);
    }
  }

  async send(message: EmailMessage): Promise<void> {
    try {
      await this.provider.send(message);
    } catch (error: any) {
      logger.error(`Email service error with provider ${this.currentProvider}:`, error);
      
      // Optional: Fallback to alternative provider
      if (this.currentProvider === 'sendgrid' && envConfig.nodeMailerUser) {
        logger.info('Attempting fallback to Nodemailer...');
        try {
          const fallbackProvider = new NodemailerService();
          await fallbackProvider.send(message);
          logger.info('Email sent successfully via fallback provider (Nodemailer)');
          return;
        } catch (fallbackError: any) {
          logger.error('Fallback email provider also failed:', fallbackError);
        }
      } else if (this.currentProvider === 'nodemailer' && envConfig.sendGridApiKey) {
        logger.info('Attempting fallback to SendGrid...');
        try {
          const fallbackProvider = new SendGridService();
          await fallbackProvider.send(message);
          logger.info('Email sent successfully via fallback provider (SendGrid)');
          return;
        } catch (fallbackError: any) {
          logger.error('Fallback email provider also failed:', fallbackError);
        }
      }
      
      throw error;
    }
  }

  switchProvider(provider: EmailProvider): void {
    this.currentProvider = provider;
    this.provider = this.createProvider(provider);
    logger.info(`Email provider switched to: ${provider}`);
  }

  getCurrentProvider(): EmailProvider {
    return this.currentProvider;
  }

  async testConnection(): Promise<{ provider: EmailProvider; connected: boolean; error?: string }> {
    try {
      if (this.provider instanceof NodemailerService) {
        const connected = await this.provider.verifyConnection();
        return { provider: this.currentProvider, connected };
      } else {
        // For SendGrid, we'll assume it's connected if we have an API key
        const connected = !!envConfig.sendGridApiKey;
        return { provider: this.currentProvider, connected };
      }
    } catch (error: any) {
      return { 
        provider: this.currentProvider, 
        connected: false, 
        error: error.message 
      };
    }
  }
}

// Export singleton instance
export const emailService = new EmailService();
export default emailService;
